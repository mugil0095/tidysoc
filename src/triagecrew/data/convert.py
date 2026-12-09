"""Stream GUIDE CSVs to Parquet and cut an incident-level sample (never loads a full file)."""

from pathlib import Path

import polars as pl

from triagecrew.data.columns import INCIDENT_KEY

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
_BUCKETS = 10_000


def csv_to_parquet(csv_path: Path, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pl.scan_csv(csv_path, infer_schema_length=100_000).sink_parquet(out_path)
    return pl.scan_parquet(out_path).select(pl.len()).collect().item()


def sample_incidents(parquet_path: Path, out_path: Path, fraction: float, seed: int = 42) -> int:
    """Keep whole incidents whose (OrgId, IncidentId) hash falls under `fraction`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keep = pl.struct(INCIDENT_KEY).hash(seed) % _BUCKETS < int(fraction * _BUCKETS)
    pl.scan_parquet(parquet_path).filter(keep).sink_parquet(out_path)
    return pl.scan_parquet(out_path).select(pl.struct(INCIDENT_KEY).n_unique()).collect().item()


def main() -> None:
    for split in ("train", "test"):
        n = csv_to_parquet(RAW / f"GUIDE_{split.capitalize()}.csv", PROCESSED / f"{split}.parquet")
        print(f"{split}: {n} rows")
    k = sample_incidents(PROCESSED / "train.parquet", PROCESSED / "train_sample.parquet", 0.05)
    print(f"train_sample: {k} incidents")


if __name__ == "__main__":
    main()
