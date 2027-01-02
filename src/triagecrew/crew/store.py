"""Case store: cases, append-only audit log, approvals, simulated actions, job queue, spot-checks.

One code path for SQLite (a file path; tests and local runs) and Postgres (a postgresql:// URL;
Compose and the VM). SQL is written once with `?` placeholders and translated for Postgres.
"""

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import psycopg

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
  case_id TEXT PRIMARY KEY, org_id TEXT, incident_id TEXT, status TEXT, reason TEXT,
  verdict_json TEXT, proposal_json TEXT, approvers_needed INTEGER DEFAULT 0,
  created_at DOUBLE PRECISION, updated_at DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS audit (seq {serial}, case_id TEXT, ts DOUBLE PRECISION, event TEXT, detail_json TEXT);
CREATE TABLE IF NOT EXISTS approvals (
  case_id TEXT, approver TEXT, decision TEXT, ts DOUBLE PRECISION, UNIQUE (case_id, approver));
CREATE TABLE IF NOT EXISTS actions (
  case_id TEXT UNIQUE, action TEXT, target_col TEXT, target_value TEXT, approved_by TEXT, ts DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY, case_key TEXT UNIQUE, source TEXT, status TEXT, worker TEXT, reason TEXT,
  attempts INTEGER DEFAULT 0, not_before DOUBLE PRECISION, created_at DOUBLE PRECISION,
  updated_at DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS tenants (username TEXT PRIMARY KEY, org_id BIGINT UNIQUE);
CREATE TABLE IF NOT EXISTS uploads (
  upload_id TEXT PRIMARY KEY, org_id BIGINT, owner TEXT, created_at DOUBLE PRECISION, data TEXT);
CREATE TABLE IF NOT EXISTS spot_checks (
  case_id TEXT PRIMARY KEY, created_at DOUBLE PRECISION, analyst TEXT, grade TEXT,
  decided_at DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS labels (
  seq {serial}, case_id TEXT, grade TEXT, analyst TEXT, role TEXT, source TEXT, ts DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS scored (
  case_id TEXT PRIMARY KEY, ts DOUBLE PRECISION, pred TEXT, p_tp DOUBLE PRECISION, features_json TEXT, version TEXT);
CREATE TABLE IF NOT EXISTS models (
  version TEXT PRIMARY KEY, stage TEXT, path TEXT, metrics_json TEXT, promoted_by TEXT, ts DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS shadow (
  case_id TEXT, candidate TEXT, ts DOUBLE PRECISION, prod_version TEXT, prod_pred TEXT, prod_p_tp DOUBLE PRECISION,
  prod_route TEXT, cand_pred TEXT, cand_p_tp DOUBLE PRECISION, cand_route TEXT, PRIMARY KEY (case_id, candidate));
"""


FIRST_UPLOAD_ORG = 1_000_000  # uploaders' own organisations start here, above GUIDE's (tenant_org)
LABEL_ROLES = ("analyst", "approver", "admin")  # whose labels count for training (Phase 4 plan)
LEARN_AT = (5, 20)  # own graded incidents at which an uploader's other cases are graded again (scripts/new_customer.py)
OWN_GRADES = "own grades"  # a job's reason: score the finished case again with them
NEW_ALERTS = "new alerts"  # a job's reason: a later file added some to the incident, so investigate it again
FOUND = "attack found"  # a job's reason: a person called the case a real attack, or approved an action on it
LINKED = "linked_attack"  # why a closed case waits for a person after all: it shares an alert with a found attack
SIMILAR = "similar_attack"  # or: the most similar earlier incident was a real attack (similar.py)
UNSURE = "model_unsure"  # or: the model sees no attack, but gives it a real chance (worker.ASK_FROM)
GRADED = "graded_in_file"  # why a person has closed a case from the start: it came with their grade
GRADINGS = ("routed_to_crew", "auto_closed", "graded_again", "graded_before")  # the audit events that carry the model's grade
COMPARED = "compared"  # one more, never shown as the case's grade: what the model says now of a case that people dealt with
UNSEEN = "status IN ('auto_closed', 'closed_no_action') AND case_id NOT IN (SELECT case_id FROM labels)"  # closed by no person


def learned(grades: int) -> int:
    """How many of the steps an organisation with this many graded incidents has reached."""
    return sum(grades >= step for step in LEARN_AT)


DECISION_S = 300  # a decision takes seconds (no LLM; one statement waits 30 s at most): after this it was cut off

# The database is away or cannot answer now (the pool's PoolTimeout is one too): worth trying again, unlike a bug.
DB_ERRORS = (psycopg.OperationalError, sqlite3.OperationalError)


def pg_pool(url: str):
    """Postgres connections that survive the server dropping them (restarts, Neon's idle suspend)."""
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    return ConnectionPool(url, min_size=1, max_size=4, open=True, check=ConnectionPool.check_connection,
                          kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": None})


class Activity:
    """This process's use of the database, over all its stores: `uses` = statements run, `writes` = those that changed
    a row. An idle worker and the metrics watch these instead of asking the database, so that it can sleep."""

    def __init__(self) -> None:
        self.lock, self.uses, self.writes = threading.Lock(), 0, 0

    def count(self, wrote: bool = False) -> None:
        with self.lock:
            self.uses += 1
            self.writes += wrote


ACTIVITY = Activity()


class CaseStore:
    def __init__(self, url: str | Path):
        self.url = str(url)
        self.pg = self.url.startswith(("postgresql://", "postgres://"))
        self.lock = threading.RLock()  # SQLite: one connection, many API threads: one statement (and its fetch) at a time
        if self.pg:
            self.pool = pg_pool(self.url)
            serial = "BIGSERIAL PRIMARY KEY"
        else:
            self.db = sqlite3.connect(self.url, check_same_thread=False, isolation_level=None, timeout=30)
            self.db.row_factory = sqlite3.Row
            serial = "INTEGER PRIMARY KEY AUTOINCREMENT"
        for stmt in SCHEMA.format(serial=serial).split(";"):
            if stmt.strip():
                self._x(stmt)
        self._add_column("scored", "version", "TEXT")  # tables made before the model registry

    def _add_column(self, table: str, column: str, kind: str) -> None:
        if self.pg:
            self._x(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {kind}")
        elif column not in {r["name"] for r in self._rows(f"PRAGMA table_info({table})")}:
            self._x(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")

    # ---------- dialect ----------
    def _run(self, sql: str, args: tuple, fetch: bool):
        if self.pg:
            ignore = "INSERT OR IGNORE INTO" in sql
            sql = sql.replace("INSERT OR IGNORE INTO", "INSERT INTO").replace("?", "%s")
            if ignore:
                sql += " ON CONFLICT DO NOTHING"
            with self.pool.connection() as conn:  # checked on checkout: a dropped connection is replaced
                cur = conn.execute(sql, args)
                return [dict(r) for r in cur.fetchall()] if fetch else cur.rowcount
        with self.lock:
            cur = self.db.execute(sql, args)
            return [dict(r) for r in cur.fetchall()] if fetch else cur.rowcount

    def _x(self, sql: str, args: tuple = ()) -> int:
        """Runs one statement; returns the number of rows it changed."""
        n = self._run(sql, args, fetch=False)
        ACTIVITY.count(wrote=n > 0)  # after the commit: whoever sees the new count finds the row
        return n

    def _insert(self, into: str, rows: list[tuple]) -> None:
        """Many rows in one statement, as each is a round trip to the database."""
        row = f"({', '.join('?' * len(rows[0]))})"
        self._x(f"INSERT {into} VALUES {', '.join([row] * len(rows))}", tuple(value for r in rows for value in r))

    def _rows(self, sql: str, args: tuple = ()) -> list[dict]:
        rows = self._run(sql, args, fetch=True)
        ACTIVITY.count()
        return rows

    # ---------- cases ----------
    def create(self, case_id: str, org_id: str, incident_id: str, status: str = "investigating",
               reason: str | None = None) -> None:
        now = time.time()
        self._x("INSERT OR IGNORE INTO cases (case_id, org_id, incident_id, status, reason, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)", (case_id, org_id, incident_id, status, reason, now, now))

    def update(self, case_id: str, **fields) -> None:
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in fields)
        self._x(f"UPDATE cases SET {cols} WHERE case_id = ?", (*fields.values(), case_id))

    def claim(self, case_id: str, from_status: str, to_status: str) -> bool:
        """Atomic compare-and-set: True only for the one caller that moved the status."""
        return self._x("UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ? AND status = ?",
                       (to_status, time.time(), case_id, from_status)) == 1

    def release_decisions(self) -> int:
        """Cases still 'deciding' after DECISION_S wait for a decision again: a process died or lost the database in
        the middle of one."""
        now = time.time()
        return self._x("UPDATE cases SET status = 'awaiting_approval', updated_at = ? "
                       "WHERE status = 'deciding' AND updated_at <= ?", (now, now - DECISION_S))

    def get(self, case_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM cases WHERE case_id = ?", (case_id,))
        return rows[0] if rows else None

    def list_cases(self, status: str | None = None) -> list[dict]:
        if status:
            return self._rows("SELECT * FROM cases WHERE status = ? ORDER BY created_at", (status,))
        return self._rows("SELECT * FROM cases ORDER BY created_at")

    def waiting(self, org_id: str) -> list[dict]:
        """An organisation's cases that wait for approval, the oldest first."""
        return self._rows("SELECT * FROM cases WHERE org_id = ? AND status = 'awaiting_approval' "
                          "ORDER BY created_at, case_id", (org_id,))

    def audit(self, case_id: str, event: str, **detail) -> None:
        self._x("INSERT INTO audit (case_id, ts, event, detail_json) VALUES (?, ?, ?, ?)",
                (case_id, time.time(), event, json.dumps(detail, default=str)))

    def audit_log(self, case_id: str) -> list[dict]:
        return self._rows("SELECT case_id, ts, event, detail_json FROM audit WHERE case_id = ? ORDER BY seq",
                          (case_id,))

    def gradings(self) -> dict[str, dict]:
        """The model's latest grading of every case (a case can be graded again after an outage).
        shortcut: reads every grading in the audit log; keep them in `cases` if there are ever tens of thousands."""
        return {r["case_id"]: json.loads(r["detail_json"]) for r in self._rows(
            f"SELECT case_id, detail_json FROM audit WHERE event IN ({', '.join('?' * len(GRADINGS))}) ORDER BY seq",
            GRADINGS)}

    def add_approval(self, case_id: str, approver: str, decision: str, ts: float | None = None) -> bool:
        """False when this person already decided on this case (one person never counts twice). `ts`: when they did, if not now."""
        return self._x("INSERT OR IGNORE INTO approvals VALUES (?, ?, ?, ?)",
                       (case_id, approver, decision, ts or time.time())) == 1

    def approvals(self, case_id: str) -> list[dict]:
        return self._rows("SELECT * FROM approvals WHERE case_id = ? ORDER BY ts", (case_id,))

    def add_action(self, case_id: str, action: str, target_col: str, target_value: str, approved_by: str) -> bool:
        """False when nothing was recorded: the case has its action already, or somebody rejected it. One statement,
        so that no rejection can land between the check and the action."""
        return self._x("INSERT OR IGNORE INTO actions SELECT ?, ?, ?, ?, ?, ? WHERE NOT EXISTS "
                       "(SELECT 1 FROM approvals WHERE case_id = ? AND decision = 'reject')",
                       (case_id, action, target_col, target_value, approved_by, time.time(), case_id)) == 1

    def actions(self, case_id: str) -> list[dict]:
        """The action that was approved on the case, also if it has been undone since (its status says so)."""
        return self._rows("SELECT * FROM actions WHERE case_id = ?", (case_id,))

    def stands_in(self, case: dict) -> list[str]:
        """The other cases at its organisation in which the very action stands that was approved on `case`, the oldest first."""
        return [r["case_id"] for r in self._rows(
            "SELECT c.case_id FROM actions this JOIN actions a ON (a.action, a.target_col, a.target_value) = "
            "(this.action, this.target_col, this.target_value) JOIN cases c ON c.case_id = a.case_id WHERE this.case_id = ? "
            "AND c.case_id <> this.case_id AND c.org_id = ? AND c.status = 'actioned' ORDER BY c.created_at, c.case_id",
            (case["case_id"], case["org_id"]))]

    def approved(self, case: dict, since: float) -> dict[str, int]:
        """The cases at its organisation in which the very action stands that `case` waits for, the oldest action first: {case: how
        many people approved it after `since`, with all the alerts that it has now}."""
        p = json.loads(case["proposal_json"])
        return {r["case_id"]: r["people"] for r in self._rows(
            "SELECT case_id, SUM(CASE WHEN p.ts > ? AND NOT EXISTS (SELECT 1 FROM audit n WHERE n.case_id = a.case_id "
            "AND n.event = 'new_alerts' AND n.ts > p.ts) THEN 1 ELSE 0 END) AS people "
            "FROM actions a JOIN cases USING (case_id) JOIN approvals p USING (case_id) WHERE (action, target_col, target_value) "
            "= (?, ?, ?) AND org_id = ? AND status = 'actioned' AND decision = 'approve' GROUP BY case_id ORDER BY MIN(a.ts)",
            (since, p["action"], p["target_col"], p["target_value"], case["org_id"]))}

    def undo(self, case_id: str, others: list[str], person: str) -> None:
        """The approved action of the case is taken back, and so it is in the `others`."""
        now, also = time.time(), {"also": others} if others else {}
        # first who did it: should the database fail in between, the person tries again, and nothing is undone without a name
        self._insert("INTO audit (case_id, ts, event, detail_json)", [
            (case, now, "undone", json.dumps({"approver": person} | (also if case == case_id else {"on": case_id})))
            for case in (case_id, *others)])
        self._x("UPDATE cases SET status = 'undone', updated_at = ? WHERE status = 'actioned' "
                f"AND case_id IN ({', '.join('?' * (1 + len(others)))})", (now, case_id, *others))

    # ---------- job queue ----------
    def enqueue(self, key: tuple[str, str], source: str) -> str:
        """Queues an incident once; returns its job id (the existing one if already queued)."""
        self.enqueue_all([key], source)
        return self._rows("SELECT job_id FROM jobs WHERE case_key = ?", (f"{key[0]}:{key[1]}",))[0]["job_id"]

    def enqueue_all(self, keys: list[tuple[str, str]], source: str) -> None:
        now = time.time()
        self._insert("OR IGNORE INTO jobs (job_id, case_key, source, status, attempts, not_before, created_at, updated_at)",
                     [(uuid.uuid4().hex, f"{org}:{incident}", source, "queued", 0, 0, now, now) for org, incident in keys])

    def claim_job(self, worker: str, lease_s: float = 1800) -> dict | None:
        """Hands the oldest ready job to exactly one worker. A job still 'running' after `lease_s` belonged to a
        worker that died (restart, crash) and is handed out again; a crew case takes about 40 s (p95 90 s)."""
        now = time.time()
        pick = ("SELECT job_id FROM jobs WHERE (status IN ('queued', 'deferred') AND not_before <= ?) "
                "OR (status = 'running' AND updated_at < ?) ORDER BY created_at LIMIT 1")
        update = (f"UPDATE jobs SET status = 'running', worker = ?, attempts = attempts + 1, updated_at = ? "
                  f"WHERE job_id = ({pick}{' FOR UPDATE SKIP LOCKED' if self.pg else ''}) RETURNING *")
        if self.pg:  # one statement; row locks keep two workers apart
            rows = self._rows(update, (worker, now, now, now - lease_s))
        else:
            with self.lock, self.db:  # commits, or rolls back on any error (a failed commit too)
                self.db.execute("BEGIN IMMEDIATE")  # SQLite: one writer at a time across processes
                rows = self._rows(update, (worker, now, now, now - lease_s))
        return rows[0] if rows else None

    def next_due(self, lease_s: float = 1800) -> float | None:
        """The earliest time there is something for a worker to do: claim_job (with the same lease) can hand out an
        unfinished job, or release_decisions can free a case. None without either. One read, as it runs at every look."""
        return self._rows("SELECT MIN(due) AS due FROM ("
                          "SELECT CASE WHEN status = 'running' THEN updated_at + ? ELSE not_before END AS due "
                          "FROM jobs WHERE status IN ('queued', 'deferred', 'running') "
                          "UNION ALL SELECT updated_at + ? FROM cases WHERE status = 'deciding') AS work",
                          (lease_s, DECISION_S))[0]["due"]

    def requeue_stuck(self) -> int:
        """Jobs marked done while their case is still 'investigating' (a crew run died and the job was later
        closed without its case) go back in the queue; such a case has no proposal, so running it again is safe."""
        return self._x("UPDATE jobs SET status = 'queued', reason = 'case left investigating', not_before = 0, "
                       "updated_at = ? WHERE status = 'done' AND case_key IN "
                       "(SELECT case_id FROM cases WHERE status = 'investigating')", (time.time(),))

    def reopen(self, case_id: str) -> bool:
        """A case that a person called a real attack goes back to the agents, unless they have looked for an action
        already or must not (it was stopped by the safety check), or the team knew of it (the grade is their file's).
        True if it did."""
        again = self._x("UPDATE cases SET status = 'investigating', reason = NULL, verdict_json = NULL, "
                        "proposal_json = NULL, updated_at = ? WHERE case_id = ? AND (status IN ('auto_closed', "
                        "'closed_no_action') OR (status IN ('escalated', 'closed_by_person') "
                        "AND reason IN (?, ?, ?, 'disagrees_with_model')) OR (reason = ? AND 'upload' <> (SELECT source "
                        "FROM labels WHERE labels.case_id = cases.case_id ORDER BY seq DESC LIMIT 1)))",
                        (time.time(), case_id, LINKED, SIMILAR, UNSURE, GRADED)) == 1
        if again:
            self.audit(case_id, "reopened")
        return again

    def attack_found(self, case_id: str) -> None:
        """After a person called the case a real attack, or approved an action on it. Its job runs whatever its status:
        the worker also looks for closed cases that share an alert with it or are most like it."""
        self.run_again(case_id, FOUND)  # first: should this process die here, the worker reopens the case
        self.reopen(case_id)

    def attacks_found(self, case_ids: list[str]) -> list[str]:
        """Those among them that people found to be real attacks: by their latest grade, else by an approved action that
        nobody has undone."""
        if not case_ids:
            return []
        found = self._found(f"case_id IN ({', '.join('?' * len(case_ids))})", *case_ids)
        return [c for c in case_ids if c in found]

    def found(self, org_id: str) -> list[str]:
        """The incidents of an organisation that people found to be real attacks."""
        return [c.split(":")[1] for c in self._found("case_id LIKE ?", f"{org_id}:%")]

    def _found(self, some: str, *values: str) -> list[str]:
        grades = {r["case_id"]: "TruePositive" for r in self._rows(
            f"SELECT case_id FROM actions WHERE {some} AND case_id NOT IN (SELECT case_id FROM cases WHERE status = 'undone')", values)}
        grades |= {r["case_id"]: r["grade"] for r in self._rows(
            f"SELECT case_id, grade FROM labels WHERE {some} ORDER BY seq", values)}
        return [c for c, grade in grades.items() if grade == "TruePositive"]

    def closed(self, org_id: str) -> list[str]:
        """The incidents of an organisation whose cases closed without a person ever looking at them."""
        return [r["incident_id"] for r in self._rows(
            f"SELECT incident_id FROM cases WHERE org_id = ? AND {UNSEEN} ORDER BY created_at", (org_id,))]

    def hand_over(self, case_id: str, reason: str, **attack) -> bool:
        """A case that closed without a person ever looking at it waits for one now. `reason`: what it has to do with which
        `attack` (LINKED, SIMILAR), or UNSURE. True if it did close that way."""
        handed = self._x(f"UPDATE cases SET status = 'escalated', reason = ?, updated_at = ? WHERE case_id = ? AND {UNSEEN}",
                         (reason, time.time(), case_id)) == 1
        if handed:
            self.audit(case_id, "escalated", reason=reason, **attack)
        return handed

    def requeue_own(self, worker: str) -> int:
        """After a database error: jobs this worker was running, or claimed without hearing back, are free again at
        once instead of after their lease. Only for the worker itself, which runs one job at a time."""
        return self._x("UPDATE jobs SET status = 'queued', updated_at = ? WHERE status = 'running' AND worker = ?",
                       (time.time(), worker))

    def run_again(self, case_id: str, reason: str = "crew state not saved") -> bool:
        """Queues the case's job whatever became of it. False while a worker holds it: that worker finishes it, or it
        is handed out again (requeue_own, or the end of its lease)."""
        self.enqueue(tuple(case_id.split(":")), source="run_again")
        return self._x("UPDATE jobs SET status = 'queued', reason = ?, not_before = 0, updated_at = ? "
                       "WHERE case_key = ? AND status <> 'running'", (reason, time.time(), case_id)) == 1

    def finish_job(self, job_id: str, status: str, reason: str | None = None) -> None:
        self._x("UPDATE jobs SET status = ?, reason = ?, updated_at = ? WHERE job_id = ?",
                (status, reason, time.time(), job_id))

    def defer_job(self, job_id: str, reason: str, delay_s: float = 600) -> None:
        now = time.time()
        self._x("UPDATE jobs SET status = 'deferred', reason = ?, not_before = ?, updated_at = ? WHERE job_id = ?",
                (reason, now + delay_s, now, job_id))

    def jobs(self, status: str | None = None) -> list[dict]:
        if status:
            return self._rows("SELECT * FROM jobs WHERE status = ? ORDER BY created_at", (status,))
        return self._rows("SELECT * FROM jobs ORDER BY created_at")

    COUNTABLE = {("jobs", "status"), ("cases", "status"), ("scored", "version"), ("shadow", "candidate")}

    def counts(self, table: str, column: str) -> dict:
        """{value: rows} by GROUP BY, for the few table/column pairs the metrics and /status use."""
        if (table, column) not in self.COUNTABLE:
            raise ValueError(f"not countable: {table}.{column}")
        return {r[column]: r["n"] for r in self._rows(f"SELECT {column}, COUNT(*) AS n FROM {table} GROUP BY {column}")}

    def escalations(self) -> dict:
        """{reason: escalated cases} by GROUP BY, for the metrics."""
        return {r["reason"]: r["n"] for r in self._rows(
            "SELECT reason, COUNT(*) AS n FROM cases WHERE status = 'escalated' GROUP BY reason")}

    # ---------- spot-checks (a sample of the cases that closed without a person, for a person) ----------
    def add_spot_check(self, case_id: str) -> None:
        self._x("INSERT OR IGNORE INTO spot_checks (case_id, created_at) VALUES (?, ?)", (case_id, time.time()))

    def least_sure(self, every: int) -> str | None:
        """Asked after each case that closed without a person: every `every` such cases, the one of the last ones that the
        model gave the highest chance of being an attack. Uploads do not count: nobody else gets to see them.
        shortcut: a case that is opened again takes one off the count, and two workers can both miss the turn: a batch is
        then a little shorter or longer; keep a counter of its own if that ever matters."""
        closed = ("FROM cases JOIN scored USING (case_id) WHERE status IN ('auto_closed', 'closed_no_action') "
                  "AND CAST(org_id AS BIGINT) < ?")
        if self._rows(f"SELECT COUNT(*) AS n {closed}", (FIRST_UPLOAD_ORG,))[0]["n"] % every:
            return None
        last = self._rows(f"SELECT case_id, p_tp {closed} ORDER BY updated_at DESC LIMIT ?", (FIRST_UPLOAD_ORG, every))
        return max(last, key=lambda c: c["p_tp"], default={"case_id": None})["case_id"]

    def spot_checks(self, open_only: bool = True) -> list[dict]:
        where = " WHERE grade IS NULL" if open_only else ""
        return self._rows(f"SELECT * FROM spot_checks{where} ORDER BY created_at")

    def record_spot_check(self, case_id: str, analyst: str, grade: str) -> bool:
        return self._x("UPDATE spot_checks SET analyst = ?, grade = ?, decided_at = ? WHERE case_id = ? "
                       "AND grade IS NULL", (analyst, grade, time.time(), case_id)) == 1

    # ---------- labels from people (corrections and spot-checks; never GUIDE's own labels) ----------
    def add_label(self, case_id: str, grade: str, analyst: str, role: str, source: str) -> None:
        self._x("INSERT INTO labels (case_id, grade, analyst, role, source, ts) VALUES (?, ?, ?, ?, ?, ?)",
                (case_id, grade, analyst, role, source, time.time()))

    def record_grades(self, grades: dict[str, str], analyst: str, role: str, source: str, event: str = "graded") -> None:
        """A person's grades, {case: grade} (the latest one per case counts), are labels for retraining. If one says real
        attack, the agents look for an action, unless they have done so. Any other grade closes a case that was handed to a
        person, and so does this one if the agents cannot go on; after an LLM outage they try again by themselves."""
        now, some = time.time(), f"case_id IN ({', '.join('?' * len(grades))})"
        self._insert("INTO labels (case_id, grade, analyst, role, source, ts)",
                     [(case, grade, analyst, role, source, now) for case, grade in grades.items()])
        self._insert("INTO audit (case_id, ts, event, detail_json)",
                     [(case, now, event, json.dumps({"analyst": analyst, "grade": g})) for case, g in grades.items()])
        for case in self._rows(f"SELECT case_id FROM cases WHERE {some}", tuple(grades)):  # the worker sees to the others
            if grades[case["case_id"]] == "TruePositive":
                self.attack_found(case["case_id"])
        self._x("UPDATE cases SET status = 'closed_by_person', updated_at = ? WHERE status = 'escalated' "
                f"AND COALESCE(reason, '') <> 'llm_unavailable' AND {some}", (now, *grades))

    def labels(self, case_id: str | None = None) -> list[dict]:
        where, args = (" WHERE case_id = ?", (case_id,)) if case_id else ("", ())
        return self._rows(f"SELECT * FROM labels{where} ORDER BY seq", args)

    def latest_labels(self) -> list[dict]:
        """One label per case: the most recent, so a wrong correction can be corrected again."""
        return list({r["case_id"]: r for r in self.labels()}.values())

    def incidents(self, org_id: int) -> list[str]:
        """The incidents somebody uploaded, those still in the queue too."""
        return [r["case_key"] for r in self._rows("SELECT case_key FROM jobs WHERE case_key LIKE ?", (f"{org_id}:%",))]

    def own_grades(self, org_id: int | str) -> dict[str, str]:
        """{case: its latest grade} of the incidents people graded in one organisation."""
        return {r["case_id"]: r["grade"] for r in self._rows(
            "SELECT case_id, grade FROM labels WHERE case_id LIKE ? ORDER BY seq", (f"{org_id}:%",))}

    def history(self, key: tuple[str, str]) -> dict:
        """What the model is given besides an incident's evidence: for an uploader's organisation, which it was not
        trained on, {incident: grade} of what people graded there, without the incident itself; nothing for GUIDE's."""
        if int(key[0]) < FIRST_UPLOAD_ORG:
            return {}
        graded = {case.split(":")[1]: grade for case, grade in self.own_grades(key[0]).items()}
        return {"grades": {incident: grade for incident, grade in graded.items() if incident != key[1]}}

    def grade_again(self, org_id: int) -> int:
        """After a grade in an uploader's organisation: at each step of LEARN_AT its other finished cases go back in the
        queue, to be scored with the grades so far. Returns how many. A step counts once, whatever is graded anew after
        it: every pass can cost LLM quota. At the last step the graded cases go back too, which costs none: many were
        scored when the model knew little, and agreement() needs what it says now."""
        graded, thread = len(self.own_grades(org_id)), f"upload:{org_id}"
        earlier = [json.loads(e["detail_json"])["grades"] for e in self.audit_log(thread) if e["event"] == "graded_again"]
        if learned(graded) <= learned(max(earlier, default=0)):
            return 0
        back = ("UPDATE jobs SET status = 'queued', reason = ?, not_before = 0, updated_at = ? "
                "WHERE status IN ('done', 'failed') AND case_key ")
        n = self._x(back + "NOT IN (SELECT case_id FROM labels) "
                    "AND case_key IN (SELECT case_id FROM cases WHERE org_id = ? AND status IN "
                    "('auto_closed', 'closed_no_action', 'awaiting_approval', 'escalated'))",
                    (OWN_GRADES, time.time(), str(org_id)))
        if learned(graded) == len(LEARN_AT):
            self._x(back + "IN (SELECT case_id FROM labels WHERE case_id LIKE ?)", (OWN_GRADES, time.time(), f"{org_id}:%"))
        self.audit(thread, "graded_again", grades=graded, cases=n)
        return n

    def agreement(self, org_id: int) -> dict[str, int]:
        """How the model's grades compare with those that people gave in an uploader's organisation. It never knew the grade
        it is compared with (history()), and it knew nearly LEARN_AT[-1] others: with fewer it was worse than it is now.
        What this says about its next grades: scripts/new_customer.py.
        shortcut: after a promotion the incidents compared before keep the old model's grade; add its version if that matters."""
        said = {e["case_id"]: json.loads(e["detail_json"]) for e in self._rows(
            f"SELECT case_id, detail_json FROM audit WHERE event IN ({', '.join('?' * (len(GRADINGS) + 1))}) "
            "AND case_id LIKE ? ORDER BY seq", (*GRADINGS, COMPARED, f"{org_id}:%"))}
        both = [(grade, said[case]["pred"]) for case, grade in self.own_grades(org_id).items()
                if said.get(case, {}).get("own_grades", 0) >= LEARN_AT[-1] - 1]
        attacks = [pred for grade, pred in both if grade == "TruePositive"]
        return {"compared": len(both), "same": sum(grade == pred for grade, pred in both),
                "attacks": len(attacks), "found": attacks.count("TruePositive")}

    def add_alerts(self, rows: dict[str, int]) -> list[str]:
        """After a later file added rows to incidents sent before ({case: how many}): the finished cases go back in the
        queue. One that is being worked on is put back by its worker, one that still waits reads them with the rest.
        Returns those a person has decided or graded: the worker leaves them as they are (worker.start_over)."""
        if not rows:
            return []
        now = time.time()
        begun = ("(status NOT IN ('queued', 'deferred') OR reason = ? OR (reason = ? AND case_key IN (SELECT case_id "
                 f"FROM cases WHERE status <> 'investigating'))) AND case_key IN ({', '.join('?' * len(rows))})")
        decided = sorted(r["case_key"] for r in self._rows(
            f"SELECT case_key FROM jobs WHERE {begun} AND (case_key IN (SELECT case_id FROM labels) "
            "OR case_key IN (SELECT case_id FROM approvals))", (OWN_GRADES, FOUND, *rows)))
        self._x(f"INSERT INTO audit (case_id, ts, event, detail_json) VALUES {', '.join(['(?, ?, ?, ?)'] * len(rows))}",
                tuple(v for case, n in rows.items()
                      for v in (case, now, "new_alerts", json.dumps({"rows": n, "decided": case in decided}))))
        self._x("UPDATE jobs SET status = 'queued', reason = ?, not_before = 0, updated_at = ? "
                f"WHERE status <> 'running' AND {begun}", (NEW_ALERTS, now, OWN_GRADES, FOUND, *rows))
        return decided

    # ---------- scored incidents (router inputs and prediction, for drift) ----------
    def add_scored(self, case_id: str, pred: str, p_tp: float, features: list[float], version: str | None) -> None:
        # full precision: many values sit exactly on a drift bin edge, and rounding would move them across it
        self._x("INSERT OR IGNORE INTO scored (case_id, ts, pred, p_tp, features_json, version) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (case_id, time.time(), pred, float(p_tp), json.dumps([float(v) for v in features]), version))

    def scored(self, since: float, limit: int | None = None, features: bool = True,
               version: str | None = None) -> list[dict]:
        """Oldest first; `limit` keeps the most recent rows, `features=False` skips the large column,
        `version` keeps one model's rows (another model's features need not mean the same)."""
        cols = "*" if features else "case_id, ts, pred, p_tp, version"
        where, args = "ts >= ?" + (" AND version = ?" if version else ""), [since] + ([version] if version else [])
        # case_id breaks ties: two rows can share a timestamp (the Windows clock moves in ~1 ms steps)
        rows = self._rows(f"SELECT {cols} FROM scored WHERE {where} ORDER BY ts DESC, case_id DESC"
                          + (" LIMIT ?" if limit else ""), tuple(args + ([limit] if limit else [])))[::-1]
        return [r | {"features": json.loads(r.pop("features_json"))} if features else r for r in rows]

    # ---------- model registry (which bundle routes incidents; bundles live under models/) ----------
    def register_model(self, version: str, path: str, metrics: dict, stage: str = "candidate") -> bool:
        return self._x("INSERT OR IGNORE INTO models (version, stage, path, metrics_json, ts) VALUES (?, ?, ?, ?, ?)",
                       (version, stage, path, json.dumps(metrics), time.time())) == 1

    def models(self) -> list[dict]:
        rows = self._rows("SELECT * FROM models ORDER BY ts, version")
        return [r | {"metrics": json.loads(r.pop("metrics_json") or "{}")} for r in rows]

    def production(self) -> dict | None:
        return next((m for m in self.models() if m["stage"] == "production"), None)

    def candidate(self) -> dict | None:
        """The newest candidate: the one the worker shadow-scores and an admin may promote."""
        return next((m for m in reversed(self.models()) if m["stage"] == "candidate"), None)

    def set_production(self, version: str, by: str, replaced: str = "retired") -> bool:
        """`version` becomes production and the current one `replaced` ('retired', or 'rolled_back' so it is never
        restored or promoted again), in one statement (never zero or two production models)."""
        now = time.time()
        return self._x("UPDATE models SET stage = CASE WHEN version = ? THEN 'production' ELSE ? END, "
                       "promoted_by = CASE WHEN version = ? THEN ? ELSE promoted_by END, ts = ? "
                       "WHERE (version = ? OR stage = 'production') "
                       "AND EXISTS (SELECT 1 FROM models WHERE version = ?)",
                       (version, replaced, version, by, now, version, version)) > 0

    def supersede_candidates(self) -> list[str]:
        """After a promotion: the older candidates were measured against the old production; none is shadowed or
        promoted any more (a newer model ships as a new version)."""
        older = [m["version"] for m in self.models() if m["stage"] == "candidate"]
        self._x("UPDATE models SET stage = 'superseded' WHERE stage = 'candidate'")
        return older

    def previous(self) -> dict | None:
        """The model production replaced last (retired at the latest promotion): what a rollback restores."""
        return next((m for m in reversed(self.models()) if m["stage"] == "retired"), None)

    # ---------- shadow scoring (the candidate scores the same incidents; it never routes anything) ----------
    def add_shadow(self, case_id: str, candidate: str, prod: dict, cand: dict) -> None:
        self._x("INSERT OR IGNORE INTO shadow (case_id, candidate, ts, prod_version, prod_pred, prod_p_tp, prod_route, "
                "cand_pred, cand_p_tp, cand_route) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (case_id, candidate, time.time(), prod.get("model_version"), prod["pred"], float(prod["p_TP"]),
                 prod["route"], cand["pred"], float(cand["p_TP"]), cand["route"]))

    def shadow_rows(self, candidate: str) -> list[dict]:
        return self._rows("SELECT * FROM shadow WHERE candidate = ? ORDER BY ts, case_id", (candidate,))

    def prune(self, older_than_s: float = 60 * 86400) -> int:
        """Drops scored and shadow rows older than `older_than_s` (reports look back 30 days at most)."""
        cutoff = time.time() - older_than_s
        return sum(self._x(f"DELETE FROM {table} WHERE ts < ?", (cutoff,)) for table in ("scored", "shadow"))

    # ---------- tenants and uploads (people's own alerts) ----------
    def tenant_org(self, username: str) -> int:
        """The uploader's own organisation number (from 1,000,000, above GUIDE's); created on first use."""
        for _ in range(5):  # two first uploads at once can race for the same number: try the next one
            rows = self._rows("SELECT org_id FROM tenants WHERE username = ?", (username,))
            if rows:
                return int(rows[0]["org_id"])
            self._x("INSERT OR IGNORE INTO tenants (username, org_id) "
                    "SELECT ?, COALESCE(MAX(org_id), ?) + 1 FROM tenants", (username, FIRST_UPLOAD_ORG - 1))
        raise RuntimeError("could not assign an organisation number")

    def org_owners(self) -> dict[int, str]:
        return {int(r["org_id"]): r["username"] for r in self._rows("SELECT org_id, username FROM tenants")}

    def add_upload(self, org_id: int, owner: str, data: bytes) -> str:
        from triagecrew.ingest import encode, new_upload_id

        upload_id = new_upload_id()
        self._x("INSERT INTO uploads VALUES (?, ?, ?, ?, ?)", (upload_id, org_id, owner, time.time(), encode(data)))
        return upload_id

    def uploads_since(self, owner: str, since: float) -> int:
        return self._rows("SELECT COUNT(*) AS n FROM uploads WHERE owner = ? AND created_at > ?", (owner, since))[0]["n"]

    def uploads(self, org_id: int | None = None) -> list[dict]:
        """Every upload with its data, or one organisation's."""
        from triagecrew.ingest import decode

        where, args = ("", ()) if org_id is None else ("WHERE org_id = ? ", (org_id,))
        return [r | {"data": decode(r["data"])}
                for r in self._rows(f"SELECT * FROM uploads {where}ORDER BY created_at", args)]

