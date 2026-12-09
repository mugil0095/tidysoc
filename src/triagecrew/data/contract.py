"""Pandera contract for raw GUIDE evidence batches."""

import pandera.polars as pa
import polars as pl

from triagecrew.data.columns import GUIDE_COLUMNS, LABELS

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
