"""Case store (SQLite now, Postgres in Phase 3): cases, append-only audit log, approvals, actions."""

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
  case_id TEXT PRIMARY KEY, org_id TEXT, incident_id TEXT, status TEXT, reason TEXT,
  verdict_json TEXT, proposal_json TEXT, approvers_needed INTEGER DEFAULT 0,
  created_at REAL, updated_at REAL);
CREATE TABLE IF NOT EXISTS audit (case_id TEXT, ts REAL, event TEXT, detail_json TEXT);
CREATE TABLE IF NOT EXISTS approvals (
  case_id TEXT, approver TEXT, decision TEXT, ts REAL, UNIQUE (case_id, approver));
CREATE TABLE IF NOT EXISTS actions (
  case_id TEXT UNIQUE, action TEXT, target_col TEXT, target_value TEXT, approved_by TEXT, ts REAL);
"""


class CaseStore:
    def __init__(self, db_path: Path):
        self.db = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def create(self, case_id: str, org_id: str, incident_id: str) -> None:
        now = time.time()
        self.db.execute(
            "INSERT OR IGNORE INTO cases (case_id, org_id, incident_id, status, created_at, updated_at) "
            "VALUES (?, ?, ?, 'investigating', ?, ?)", (case_id, org_id, incident_id, now, now))

    def update(self, case_id: str, **fields) -> None:
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in fields)
        self.db.execute(f"UPDATE cases SET {cols} WHERE case_id = ?", (*fields.values(), case_id))

    def claim(self, case_id: str, from_status: str, to_status: str) -> bool:
        """Atomic compare-and-set: True only for the one caller that moved the status."""
        cur = self.db.execute("UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ? AND status = ?",
                              (to_status, time.time(), case_id, from_status))
        return cur.rowcount == 1

    def get(self, case_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        return dict(row) if row else None

    def list_cases(self, status: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM cases", ()
        if status:
            sql, args = sql + " WHERE status = ?", (status,)
        return [dict(r) for r in self.db.execute(sql + " ORDER BY created_at", args)]

    def audit(self, case_id: str, event: str, **detail) -> None:
        self.db.execute("INSERT INTO audit VALUES (?, ?, ?, ?)",
                        (case_id, time.time(), event, json.dumps(detail, default=str)))

    def audit_log(self, case_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM audit WHERE case_id = ? ORDER BY rowid", (case_id,))]

    def add_approval(self, case_id: str, approver: str, decision: str) -> bool:
        """False when this person already decided on this case (one person never counts twice)."""
        cur = self.db.execute("INSERT OR IGNORE INTO approvals VALUES (?, ?, ?, ?)",
                              (case_id, approver, decision, time.time()))
        return cur.rowcount == 1

    def approvals(self, case_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM approvals WHERE case_id = ? ORDER BY ts", (case_id,))]

    def add_action(self, case_id: str, action: str, target_col: str, target_value: str, approved_by: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO actions VALUES (?, ?, ?, ?, ?, ?)",
                        (case_id, action, target_col, target_value, approved_by, time.time()))

    def actions(self, case_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM actions WHERE case_id = ?", (case_id,))]
