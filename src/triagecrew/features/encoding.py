"""Smoothed per-class target encoding: out-of-fold on train, fitted table for valid/test."""

from collections.abc import Sequence

import polars as pl

from triagecrew.data.columns import BP, FP, TP

_SHORT = {TP: "TP", BP: "BP", FP: "FP"}
SMOOTHING = 20.0  # incidents of the overall mix added to a value's own


def _names(col: str) -> list[str]:
    return [f"te_{col}_{s}" for s in _SHORT.values()]


def _prior(df: pl.DataFrame, label: str) -> dict[str, float]:
    lab = df[label].drop_nulls()
    return {c: float((lab == c).mean()) for c in _SHORT}


def _table(df: pl.DataFrame, col: str, label: str, smoothing: float, prior: dict) -> pl.DataFrame:
    lab = pl.col(label)
    return (
        df.filter(lab.is_not_null())
        .group_by(col)
        .agg(
            (((lab == c).sum() + smoothing * prior[c]) / (pl.len() + smoothing)).alias(n)
            for c, n in zip(_SHORT, _names(col))
        )
    )


def fit_target_encoder(
    df: pl.DataFrame, col: str, label: str = "label", smoothing: float = SMOOTHING
) -> dict:
    prior = _prior(df, label)
    return {"prior": prior, "table": _table(df, col, label, smoothing, prior)}


def by_value(table: pl.DataFrame, col: str) -> dict[str, dict[str, float]]:
    """The fitted table as it is saved with a model: {value of `col`: {column: share}}."""
    return {str(r[col]): {k: v for k, v in r.items() if k != col} for r in table.iter_rows(named=True)}


def apply_target_encoder(df: pl.DataFrame, col: str, encoder: dict) -> pl.DataFrame:
    """Unseen values get the training prior."""
    out = df.join(encoder["table"], on=col, how="left")
    return out.with_columns(
        pl.col(n).fill_null(encoder["prior"][c]) for c, n in zip(_SHORT, _names(col))
    )


def oof_target_encode(
    df: pl.DataFrame,
    col: str,
    label: str = "label",
    folds: int = 5,
    seed: int = 42,
    smoothing: float = SMOOTHING,
) -> pl.DataFrame:
    """Each row is encoded from the other folds only; smoothing uses the global train prior."""
    prior = _prior(df, label)
    df = df.with_columns((pl.int_range(pl.len()).shuffle(seed) % folds).alias("_fold"))
    parts = []
    for f in range(folds):
        rest, part = df.filter(pl.col("_fold") != f), df.filter(pl.col("_fold") == f)
        enc = {"prior": prior, "table": _table(rest, col, label, smoothing, prior)}
        parts.append(apply_target_encoder(part, col, enc))
    return pl.concat(parts).drop("_fold")


def as_new_customers(df: pl.DataFrame, cols: Sequence[str], grades: Sequence[int] = (0, 5, 20, 50), each: int = 30,
                     seed: int = 42) -> pl.DataFrame:
    """Labelled incidents once more, as if a new customer had sent them: encoded from only 0, 5, 20 or 50 graded incidents
    of their own organisation, the way Scorer.with_history does it. Otherwise nearly every training incident has a long
    history, and the model never learns to do without. At most `each` per organisation and number of grades, so that the
    large ones do not decide what an unknown organisation looks like."""
    prior = _prior(df, "label")
    df = df.sample(fraction=1, shuffle=True, seed=seed).with_columns(
        _nth=pl.int_range(pl.len()).over("OrgId"),
        top_detector=pl.concat_str("OrgId", pl.lit("/"), "top_detector"))  # its history is its own, like its organisation's
    out = []
    for k in grades:
        graded, rows = df.filter(pl.col("_nth") < k), df.filter(pl.col("_nth").is_between(k, k + each - 1))
        for col in cols:
            rows = apply_target_encoder(rows, col, {"prior": prior, "table": _table(graded, col, "label", SMOOTHING, prior)})
        out.append(rows)
    return pl.concat(out).drop("_nth")
