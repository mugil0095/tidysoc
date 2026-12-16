"""People's labels (latest per case) as a parquet file for retraining.

  python scripts/export_labels.py --out data/labels.parquet      # DATABASE_URL, else data/crew/cases.db
"""

import argparse
import os
from pathlib import Path

import polars as pl

from triagecrew.crew.store import CaseStore


def export(store: CaseStore, out: Path) -> int:
    rows = [r for r in store.latest_labels() if ":" in r["case_id"]]
    df = pl.DataFrame({
        "OrgId": [int(r["case_id"].split(":")[0]) for r in rows],
        "IncidentId": [int(r["case_id"].split(":")[1]) for r in rows],
        "IncidentGrade": [r["grade"] for r in rows],
        "labelled_by": [r["analyst"] for r in rows],
        "role": [r["role"] for r in rows],
        "source": [r["source"] for r in rows],
        "ts": [float(r["ts"]) for r in rows],
    }, schema={"OrgId": pl.Int64, "IncidentId": pl.Int64, "IncidentGrade": pl.String, "labelled_by": pl.String,
               "role": pl.String, "source": pl.String, "ts": pl.Float64})
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    return df.height


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/labels.parquet"))
    a = ap.parse_args()
    n = export(CaseStore(os.environ.get("DATABASE_URL") or "data/crew/cases.db"), a.out)
    print(f"{n} label(s) -> {a.out}")
