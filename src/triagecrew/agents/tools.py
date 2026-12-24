"""Read-only evidence tools. Every number is computed here by SQL, never by the LLM.

`live` = the incidents being triaged (GUIDE test). `history` = earlier graded incidents (GUIDE
train). Entity history and blast radius look at both; similar incidents only at graded history.
Only rows earlier than the incident's first timestamp count as history (GUIDE timestamps carry
deliberate noise, so "earlier" is approximate).
"""

import json
import statistics
from pathlib import Path

import duckdb
import polars as pl

from triagecrew.agents.schemas import EvidenceItem
from triagecrew.crew.store import FIRST_UPLOAD_ORG
from triagecrew.data.columns import ACCOUNT_COLS, DEVICE_COLS, ENTITY_COLS, GUIDE_COLUMNS, MISSING_IDS

LEAKAGE = {"IncidentGrade", "ActionGrouped", "ActionGranular"}
# the only columns entity history, similar incidents and blast radius read
CORE_COLUMNS = ["OrgId", "IncidentId", "AlertId", "Timestamp", "IncidentGrade", *ENTITY_COLS, "CountryCode"]
_TS = "try_cast(replace(CAST(Timestamp AS VARCHAR), 'Z', '') AS TIMESTAMP)"
_KEY = "CAST(OrgId AS VARCHAR) = ? AND CAST(IncidentId AS VARCHAR) = ?"


def _q(path: Path) -> str:
    return "'" + Path(path).as_posix().replace("'", "''") + "'"


def _valid(col: str) -> str:
    missing = MISSING_IDS.get(col)
    cond = f"{col} IS NOT NULL"
    return cond + (f" AND CAST({col} AS VARCHAR) <> '{missing}'" if missing else "")


def _is_missing(col: str, value) -> bool:
    return value is None or str(value) == MISSING_IDS.get(col)


class EvidenceStore:
    def __init__(self, live_path: Path, history_path: Path | None = None, attack_path: Path | None = None,
                 uploads: Path | None = None):
        """`uploads`: a file pattern for uploaded alerts; re-read on every query, so new uploads need no restart."""
        self.con = duckdb.connect()
        cols, core = ", ".join(GUIDE_COLUMNS), ", ".join(CORE_COLUMNS)
        files = f"[{_q(live_path)}, {_q(uploads)}]" if uploads else _q(live_path)
        self.con.execute(f"CREATE VIEW live AS SELECT {cols}, {_TS} AS ts FROM read_parquet({files}, union_by_name=true)")
        if history_path:
            self.con.execute(
                f"CREATE VIEW history AS SELECT {core}, {_TS} AS ts FROM read_parquet({_q(history_path)})"
            )
        else:
            self.con.execute(f"CREATE VIEW history AS SELECT {core}, ts FROM live WHERE false")
        self.con.execute(
            f"CREATE VIEW allrows AS SELECT {core}, ts FROM live UNION ALL SELECT {core}, ts FROM history"
        )
        self.attack = self._load_attack(attack_path) if attack_path else {}

    # ---------- helpers ----------
    def _rows(self, sql: str, params: list) -> list[tuple]:
        return self.con.execute(sql, params).fetchall()

    def _first_ts(self, key: tuple[str, str]):
        return self._rows(f"SELECT min(ts) FROM live WHERE {_KEY}", list(key))[0][0]

    def _cooccur(self, col: str, org: str, alert_sql: str, params: list) -> set[str]:
        """Valid values of `col` on rows of the same org whose AlertId is in `alert_sql`."""
        rows = self._rows(
            f"SELECT DISTINCT CAST({col} AS VARCHAR) FROM allrows WHERE CAST(OrgId AS VARCHAR) = ? "
            f"AND {_valid(col)} AND AlertId IN ({alert_sql})",
            [org, *params],
        )
        return {r[0] for r in rows}

    # ---------- tools ----------
    def incident_items(self, key: tuple[str, str], max_rows: int = 30) -> list[EvidenceItem]:
        """A summary item, then at most `max_rows` evidence rows spread across entity types
        (some incidents have >10,000 rows): the first ones, and for an uploaded incident, which can get more alerts
        later, the first and the last ones."""
        n_rows, n_alerts, t0, t1 = self._rows(
            f"SELECT count(*), count(DISTINCT AlertId), min(ts), max(ts) FROM live WHERE {_KEY}", list(key)
        )[0]
        types = dict(self._rows(
            f"SELECT CAST(EntityType AS VARCHAR), count(*) FROM live WHERE {_KEY} AND EntityType IS NOT NULL "
            "GROUP BY 1 ORDER BY 1", list(key)))
        cats = [r[0] for r in self._rows(
            f"SELECT DISTINCT CAST(Category AS VARCHAR) FROM live WHERE {_KEY} AND Category IS NOT NULL ORDER BY 1",
            list(key))]
        mitre = [r[0] for r in self._rows(
            f"SELECT DISTINCT t FROM (SELECT unnest(string_split(CAST(MitreTechniques AS VARCHAR), ';')) AS t "
            f"FROM live WHERE {_KEY}) WHERE t IS NOT NULL AND t <> '' ORDER BY 1", list(key))]
        cols = [c for c in GUIDE_COLUMNS if c not in LEAKAGE]
        rank = "row_number() OVER (PARTITION BY EntityType ORDER BY ts, CAST(Id AS VARCHAR))"
        if int(key[0]) >= FIRST_UPLOAD_ORG:
            rank = (f"least({rank}, "
                    "row_number() OVER (PARTITION BY EntityType ORDER BY ts DESC, CAST(Id AS VARCHAR) DESC))")
        rows = self._rows(
            f"SELECT {', '.join(f'CAST({c} AS VARCHAR)' for c in cols)} FROM ("
            f"SELECT *, {rank} AS rn "
            f"FROM live WHERE {_KEY} ORDER BY rn, ts, CAST(Id AS VARCHAR) LIMIT ?) ORDER BY ts, CAST(Id AS VARCHAR)",
            [*key, max_rows],
        )
        summary = {
            "evidence_rows": int(n_rows), "alerts": int(n_alerts), "rows_shown": len(rows),
            "entity_types": {k: int(v) for k, v in types.items()}, "categories": cats,
            "mitre_techniques": mitre,
            "duration_minutes": round((t1 - t0).total_seconds() / 60, 1) if t0 and t1 else None,
        }
        items = [EvidenceItem(evidence_id=f"ev:{key[0]}:{key[1]}:summary", source="incident_summary", facts=summary)]
        for r in rows:
            facts = {c: v for c, v in zip(cols, r) if not _is_missing(c, v)}
            items.append(EvidenceItem(evidence_id=f"ev:{key[0]}:{key[1]}:{facts['Id']}", source="incident", facts=facts))
        return items

    def entity_history(self, key: tuple[str, str], entity_col: str, entity_value) -> EvidenceItem:
        eid = f"hist:{entity_col}:{entity_value}"
        if entity_col not in ENTITY_COLS or _is_missing(entity_col, entity_value):
            return EvidenceItem(evidence_id=eid, source="entity_history", facts={"missing_value": True})
        org, value, first = key[0], str(entity_value), self._first_ts(key)
        match = f"CAST(OrgId AS VARCHAR) = ? AND CAST({entity_col} AS VARCHAR) = ?"
        here_alerts = (f"SELECT AlertId FROM live WHERE {_KEY} AND CAST({entity_col} AS VARCHAR) = ?",
                       [*key, value])
        prior_alerts = (f"SELECT AlertId FROM allrows WHERE {match} AND ts < ?", [org, value, first])
        prior = self._rows(
            f"SELECT count(DISTINCT IncidentId), max(ts) FROM allrows WHERE {match} AND ts < ?",
            [org, value, first],
        )[0]
        per_incident = [r[0] for r in self._rows(
            f"SELECT count(DISTINCT AlertId) FROM allrows WHERE {match} AND ts < ? GROUP BY IncidentId",
            [org, value, first],
        )]
        n_here = len({r[0] for r in self._rows(*here_alerts)})

        def new_values(col: str):
            """None without earlier ones to compare with: in an account's first alerts everything is new, and the agents
            took that for a sign of an attack (scripts/eval_agents.py)."""
            here, earlier = self._cooccur(col, org, *here_alerts), self._cooccur(col, org, *prior_alerts)
            return bool(here - earlier) if here and earlier else None

        is_account = entity_col in ACCOUNT_COLS
        facts = {
            "prior_incidents": int(prior[0]),
            "minutes_since_last_seen": (round((first - prior[1]).total_seconds() / 60, 1) if prior[1] else None),
            "is_new_device": new_values("DeviceId") if is_account else None,
            "is_new_ip": new_values("IpAddress") if is_account else None,
            "country_id_changed": new_values("CountryCode"),
            "alerts_in_this_incident": n_here,
            "is_unusual_volume": (n_here > 3 * statistics.median(per_incident) if len(per_incident) >= 3 else None),
        }
        return EvidenceItem(evidence_id=eid, source="entity_history", facts=facts)

    def similar_incidents(self, key: tuple[str, str], k: int = 3, max_values: int = 20) -> EvidenceItem:
        org, first = key[0], self._first_ts(key)
        parts, params = [], []
        for col in ENTITY_COLS:  # the incident's most frequent values per column, capped
            vals = [r[0] for r in self._rows(
                f"SELECT CAST({col} AS VARCHAR) FROM live WHERE {_KEY} AND {_valid(col)} "
                "GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT ?", [*key, max_values])]
            if vals:
                parts.append(
                    f"SELECT DISTINCT CAST(IncidentId AS VARCHAR) AS inc, '{col}:' || CAST({col} AS VARCHAR) AS ent, "
                    f"ts FROM history WHERE CAST(OrgId AS VARCHAR) = ? AND ts < ? "
                    f"AND CAST({col} AS VARCHAR) IN ({', '.join('?' * len(vals))})")
                params += [org, first, *vals]
        found = []
        if parts:
            found = self._rows(
                f"WITH m AS ({' UNION ALL '.join(parts)}), top AS (SELECT inc, count(DISTINCT ent) AS shared, "
                "max(ts) AS last FROM m GROUP BY inc ORDER BY shared DESC, last DESC LIMIT ?) "
                "SELECT top.inc, top.shared, (SELECT mode(IncidentGrade) FROM history h WHERE "
                "CAST(h.OrgId AS VARCHAR) = ? AND CAST(h.IncidentId AS VARCHAR) = top.inc) "
                "FROM top ORDER BY top.shared DESC, top.last DESC",
                [*params, k, org],
            )
        incidents = [{"incident_id": i, "shared_entities": int(s), "grade": g} for i, s, g in found]
        return EvidenceItem(evidence_id=f"sim:{org}:{key[1]}", source="similar_incidents",
                            facts={"incidents": incidents})

    def attack_technique(self, technique_id: str) -> EvidenceItem:
        tid = str(technique_id).strip().upper()
        info = self.attack.get(tid)
        return EvidenceItem(evidence_id=f"attck:{tid}", source="mitre_attack",
                            facts=info if info else {"found": False})

    def blast_radius(self, key: tuple[str, str], entity_col: str, entity_value) -> dict:
        if _is_missing(entity_col, entity_value):
            return {"distinct_devices": 0, "distinct_accounts": 0}
        org = key[0]
        alerts = (f"SELECT AlertId FROM allrows WHERE CAST(OrgId AS VARCHAR) = ? "
                  f"AND CAST({entity_col} AS VARCHAR) = ?", [org, str(entity_value)])
        accounts = set()
        for col in ACCOUNT_COLS:
            accounts |= {f"{col}:{v}" for v in self._cooccur(col, org, *alerts)}
        # many rows give a device's name without its id; those with an id have both, so the two are not added up
        return {"distinct_devices": max(len(self._cooccur(col, org, *alerts)) for col in DEVICE_COLS),
                "distinct_accounts": len(accounts)}

    @staticmethod
    def _load_attack(path: Path) -> dict:
        out = {}
        for o in json.loads(Path(path).read_text(encoding="utf-8")).get("objects", []):
            if o.get("type") != "attack-pattern" or o.get("revoked") or o.get("x_mitre_deprecated"):
                continue
            ref = next((r for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"), None)
            if ref:
                out[ref["external_id"]] = {
                    "name": o.get("name"),
                    "tactics": [p["phase_name"] for p in o.get("kill_chain_phases", [])],
                    "description": (o.get("description") or "")[:300],
                }
        return out


def build_index(live_src: Path, history_src: Path, out_dir: Path) -> tuple[Path, Path]:
    """Sorted copies for fast lookups: every query filters on OrgId, so sorting by it lets DuckDB
    skip row groups. History keeps only CORE_COLUMNS. Streams; never loads a full file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    live_out, hist_out = out_dir / "evidence_live.parquet", out_dir / "evidence_history.parquet"
    order = ["OrgId", "IncidentId"]
    pl.scan_parquet(live_src).select(GUIDE_COLUMNS).sort(order).sink_parquet(live_out, row_group_size=50_000)
    pl.scan_parquet(history_src).select(CORE_COLUMNS).sort(order).sink_parquet(hist_out, row_group_size=50_000)
    return live_out, hist_out
