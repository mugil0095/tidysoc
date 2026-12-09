"""Data contract for GUIDE evidence: a Pandera schema for in-memory batches and a lazy check
that runs on full files before any feature is built."""

from datetime import datetime, timezone

import pandera.polars as pa
import polars as pl

from triagecrew.data.columns import GUIDE_COLUMNS, LABELS, TS_FORMAT

_SCHEMA = pa.DataFrameSchema(
    {c: pa.Column(nullable=True) for c in GUIDE_COLUMNS}
    | {
        "OrgId": pa.Column(nullable=False),
        "IncidentId": pa.Column(nullable=False),
        "IncidentGrade": pa.Column(nullable=True, checks=pa.Check.isin(LABELS)),
    },
    strict=False,  # the test file may carry extra columns
)


def validate_evidence(df: pl.DataFrame) -> pl.DataFrame:
    return _SCHEMA.validate(df)


def check_evidence(evidence: pl.LazyFrame, now: datetime | None = None) -> dict:
    """Streams a file once; raises ValueError on missing columns, unknown grades, null keys,
    unparseable or future timestamps."""
    missing = [c for c in GUIDE_COLUMNS if c not in evidence.collect_schema().names()]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    raw = pl.col("Timestamp").cast(pl.String)
    ts = raw.str.to_datetime(TS_FORMAT, strict=False, time_zone="UTC")
    now = now or datetime.now(timezone.utc)
    stats = evidence.select(
        rows=pl.len(),
        null_keys=(pl.col("OrgId").is_null() | pl.col("IncidentId").is_null()).sum(),
        bad_ts=(raw.is_not_null() & ts.is_null()).sum(),
        future_ts=(ts > now).sum(),
        grades=pl.col("IncidentGrade").cast(pl.String).drop_nulls().unique().implode(),
    ).collect().row(0, named=True)
    unknown = sorted(set(stats["grades"]) - set(LABELS))
    if unknown:
        raise ValueError(f"unknown IncidentGrade values: {unknown}")
    for key, what in (("null_keys", "rows without OrgId/IncidentId"),
                      ("bad_ts", "unparseable timestamps"), ("future_ts", "future timestamps")):
        if stats[key]:
            raise ValueError(f"{stats[key]} {what}")
    return {"rows": stats["rows"], "grades": sorted(stats["grades"])}
