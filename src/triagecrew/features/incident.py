"""One feature row per incident (OrgId, IncidentId). Vocabularies are fitted on train only."""

import polars as pl

from triagecrew.data.columns import INCIDENT_KEY, TS_FORMAT

MITRE_SEP = ";"  # shortcut: from the paper's examples; confirm on real data (docs/data-notes.md)
COUNTED = {"Category": "cat", "EntityType": "ent", "SuspicionLevel": "sus", "LastVerdict": "ver"}


def _mitre_tokens() -> pl.Expr:
    return pl.col("MitreTechniques").cast(pl.String).str.split(MITRE_SEP)


def fit_vocabs(evidence: pl.LazyFrame, k_mitre: int = 50, k_cat: int = 30) -> dict[str, list[str]]:
    """Top-k values per counted column (by rows) and top-k MITRE techniques (by incidents)."""
    vocabs = {}
    for col in COUNTED:
        top = (
            evidence.select(pl.col(col).cast(pl.String)).drop_nulls()
            .group_by(col).len().sort(["len", col], descending=[True, False]).head(k_cat)
            .collect()
        )
        vocabs[col] = top[col].to_list()
    mitre = (
        evidence.select(*INCIDENT_KEY, t=_mitre_tokens()).explode("t")
        .filter(pl.col("t").is_not_null() & (pl.col("t") != "")).unique()
        .group_by("t").len().sort(["len", "t"], descending=[True, False]).head(k_mitre).collect()
    )
    vocabs["mitre"] = mitre["t"].to_list()
    return vocabs


def build_incident_features(
    evidence: pl.LazyFrame, vocabs: dict[str, list[str]]
) -> tuple[pl.DataFrame, dict]:
    ts = pl.col("Timestamp").cast(pl.String).str.to_datetime(TS_FORMAT, strict=False)
    grade = pl.col("IncidentGrade").drop_nulls()
    aggs = [
        pl.len().alias("n_evidence"),
        pl.col("AlertId").n_unique().alias("n_alerts"),
        pl.col("EntityType").drop_nulls().n_unique().alias("n_entity_types"),
        pl.col("DetectorId").drop_nulls().n_unique().alias("n_detectors"),
        ((ts.max() - ts.min()).dt.total_seconds() / 60).cast(pl.Float64).alias("duration_min"),
        pl.col("DetectorId").cast(pl.String).drop_nulls().mode().sort().first().alias("top_detector"),
        grade.mode().sort().first().alias("label"),
        (grade.n_unique() > 1).alias("_inconsistent"),
    ]
    for col, prefix in COUNTED.items():
        vals = pl.col(col).cast(pl.String)
        aggs += [(vals == v).sum().alias(f"{prefix}_{v}") for v in vocabs[col]]
        aggs.append((vals.is_not_null() & ~vals.is_in(vocabs[col])).sum().alias(f"{prefix}_other"))
    tokens = _mitre_tokens()
    aggs += [tokens.list.contains(t).any().cast(pl.Int8).alias(f"mitre_{t}") for t in vocabs["mitre"]]

    # sorted: group_by order is arbitrary and later splits/folds are positional
    feats = evidence.group_by(INCIDENT_KEY).agg(aggs).collect().sort(INCIDENT_KEY)
    report = {
        "incidents": feats.height,
        "null_grade": feats["label"].null_count(),
        "inconsistent_grade": int(feats["_inconsistent"].sum()),
    }
    return feats.drop("_inconsistent"), report
