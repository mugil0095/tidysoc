"""The most similar earlier incident that people graded. If that was a real attack, a person looks at this incident too,
whatever the model says of it. scripts/similar_attacks.py measures how many attacks that finds."""

import polars as pl

from triagecrew.data.columns import ENTITY_COLS, INCIDENT_KEY, MISSING_IDS, TP, TS_FORMAT

MIN_SHARED = 2  # a single shared value can be a server or an address that everybody uses
TIME = pl.col("Timestamp").cast(pl.String).str.to_datetime(TS_FORMAT, strict=False)
SOON = pl.col("began") <= pl.col("last") + pl.duration(days=1)  # of alike(): at most a day after the last trace that both share


def _values(rows: pl.LazyFrame, cols: tuple = ENTITY_COLS) -> pl.LazyFrame:
    """One row per id of an account, device, address or file in the evidence."""
    return pl.concat([rows.filter(pl.col(c).is_not_null() & (pl.col(c).cast(pl.String) != MISSING_IDS[c])).select(
        *INCIDENT_KEY, value=pl.concat_str(pl.lit(f"{c}:"), pl.col(c).cast(pl.String)), time=TIME) for c in cols])


def alike(rows: pl.LazyFrame, graded: pl.LazyFrame) -> pl.LazyFrame:
    """The incidents of `rows` next to each earlier one of their organisation in `graded` that has a value of theirs
    (`shared`: how many). Only what was there before an incident began counts."""
    began = rows.group_by(INCIDENT_KEY).agg(began=TIME.min())
    grade = graded.group_by(INCIDENT_KEY).agg(pl.col("IncidentGrade").drop_nulls().mode().sort().first())
    return (_values(rows).select(*INCIDENT_KEY, "value").unique().join(began, on=INCIDENT_KEY)
            .join(_values(graded), on=["OrgId", "value"], suffix="_other").filter(pl.col("time") < pl.col("began"))
            .group_by(*INCIDENT_KEY, "began", "IncidentId_other").agg(shared=pl.col("value").n_unique(), last=pl.col("time").max())
            .join(grade.drop_nulls(), left_on=["OrgId", "IncidentId_other"], right_on=INCIDENT_KEY))


def similar_attacks(pairs: pl.LazyFrame) -> pl.LazyFrame:
    """The incidents of alike() whose most similar earlier one, the latest of equals, was a real attack."""
    closest = pairs.sort("shared", "last", "IncidentId_other", descending=True).group_by(INCIDENT_KEY, maintain_order=True).first()
    return closest.filter((pl.col("IncidentGrade") == TP) & (pl.col("shared") >= MIN_SHARED))
