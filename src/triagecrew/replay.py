"""Replays GUIDE test incidents into the queue in the order their first alert arrived.

  python -m triagecrew.replay --limit 200 --speed 2      # 2 incidents per second
"""

import argparse
import os
import time
from pathlib import Path

import polars as pl

from triagecrew.crew.store import CaseStore


def first_alert_order(path: Path, limit: int | None = None) -> pl.DataFrame:
    """(OrgId, IncidentId, first) of the incidents in `path`, in the order the replay feeds them."""
    return (pl.scan_parquet(path).group_by("OrgId", "IncidentId").agg(pl.col("Timestamp").min().alias("first"))
            .sort("first", "OrgId", "IncidentId").head(limit or 10**12).collect())


def replay(cases: CaseStore, path: Path, speed: float = 0, limit: int | None = None) -> int:
    order, queued = first_alert_order(path, limit), {j["case_key"] for j in cases.jobs()}
    for org, inc, _ in order.iter_rows():
        if f"{org}:{inc}" in queued:  # no pause for it: after a restart the new ones come at once
            continue
        cases.enqueue((str(org), str(inc)), source="replay")
        if speed > 0:
            time.sleep(1 / speed)
    return order.height


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", type=Path, default=Path("data/processed/evidence_live.parquet"))
    ap.add_argument("--speed", type=float, default=0, help="incidents per second; 0 = as fast as possible")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    home = Path(os.environ.get("TRIAGECREW_HOME", "data/crew"))
    home.mkdir(parents=True, exist_ok=True)
    print(replay(CaseStore(os.environ.get("DATABASE_URL") or home / "cases.db"), a.path, a.speed, a.limit))
