"""How the model does for a new customer, before and after they grade a few of their own incidents.

The models have seen nearly every organisation in GUIDE, so the recipe is trained again here without a fifth of them. Those
play the new customers. Each grades a few of its first 50 incidents (one uploaded file) or has graded them all before, with
GUIDE's own grades; the model learns from them the way it does in the app (Scorer.with_history) and is measured on the
organisation's next 100.

  python -m scripts.new_customer --version v4    # its recipe; about 6 min -> its part of results/phase4/new_customer.json,
                                                 # then scripts/write_results.py
"""

import argparse
import json
from pathlib import Path
from zlib import crc32

import polars as pl

from triagecrew.crew.store import LEARN_AT
from triagecrew.data.columns import INCIDENT_KEY, LABELS, TP
from triagecrew.features.encoding import by_value
from triagecrew.features.incident import build_incident_features, fit_vocabs
from triagecrew.model.metrics import evaluate
from triagecrew.model.train import feature_matrix, predict_proba
from triagecrew.pipeline import CAP_CONFIDENCE, MAX_TP_AUTOCLOSED, train_recipe
from triagecrew.router.threshold import choose_threshold
from triagecrew.score import Scorer
from triagecrew.similar import alike, similar_attacks
from triagecrew.worker import ASK_FROM, COUNTS_S, SURE

FILE, AFTER = 50, 100  # incidents of each organisation that it grades from, and the ones after them that are measured
# How trust() groups the organisations. Chosen on others (crc32 % 5 == 1), before these were looked at.
SAME, FOUND = (0.95, 0.8, 0.6, 0), (0.8, 0.5, 0)
FEW_ATTACKS = 3  # with fewer among its grades the model hardly found any later on, even where it had found those
DRAWS = 5  # of the incidents that people grade, for settled(): these are few cases, and one organisation can change a lot


def train_scorer(evidence: pl.LazyFrame) -> Scorer:
    """The pipeline's recipe on these incidents, as the app would use it."""
    vocabs = fit_vocabs(evidence)
    models, encoders, _, valid = train_recipe(build_incident_features(evidence, vocabs)[0])
    encoders = {col: enc | {"table": by_value(enc["table"], col)} for col, enc in encoders.items()}
    X, y = feature_matrix(valid, models["features"])
    p = predict_proba(models["lgbm"], X)
    threshold = choose_threshold(p[:, 0], y == TP, p.argmax(1) == LABELS.index(TP), MAX_TP_AUTOCLOSED, CAP_CONFIDENCE)
    return Scorer(vocabs, models["features"], encoders, threshold, models["lgbm"], models["lgbm_raw"])


def in_order(evidence: pl.LazyFrame) -> pl.DataFrame:
    """The graded incidents, numbered from 0 within their organisation by the time they started."""
    incidents = evidence.group_by(INCIDENT_KEY).agg(
        pl.col("Timestamp").min(), label=pl.col("IncidentGrade").drop_nulls().mode().sort().first())
    return (incidents.filter(pl.col("label").is_not_null()).sort("OrgId", "Timestamp", "IncidentId").collect()
            .with_columns(nth=pl.int_range(pl.len()).over("OrgId")))


def measure(scorer: Scorer, evidence: pl.LazyFrame, graded: pl.LazyFrame) -> dict:
    """The model on `evidence` once it has learned from `graded`. `asked`: the incidents it sees no attack in that go to a
    person all the same, as it is not sure (ASK_FROM) or the most similar one in `graded` was a real attack (similar.py)."""
    scorer = scorer.with_history(graded)
    feats, X = scorer.matrix(evidence)
    p = predict_proba(scorer.model, X)
    m = evaluate(feats["label"].to_numpy(), p, list(LABELS))
    closed = pl.Series(scorer.routes(evidence, feats, p)) == "fast_path"
    like = similar_attacks(alike(evidence, graded)).collect().select(*INCIDENT_KEY, like=pl.lit(True))
    asked = feats.with_columns(chance=pl.Series(p[:, LABELS.index(TP)])).filter(pl.Series(p.argmax(axis=1) != LABELS.index(TP))).join(
        like, on=INCIDENT_KEY, how="left").filter((pl.col("chance") >= ASK_FROM) | pl.col("like"))
    return {"macro_f1": round(m["macro_f1"], 4), "tp_missed_rate": round(m["tp_missed_rate"], 4),
            "closed": round(closed.mean(), 4), "attacks_closed": int((closed & (feats["label"] == TP)).sum()),
            "asked": asked.height, "attacks_asked": int((asked["label"] == TP).sum())}


def settled(model: Scorer, rows: pl.LazyFrame) -> dict:
    """How many `later` cases in `rows` an approval would settle if the model's chance counted there as it does elsewhere
    (approved_before() in worker.py, estimated as in scripts/same_action.py), and how many of them are attacks."""
    from scripts.same_action import DAY, involved, likely, people  # these three use this file
    from scripts.stress import graded
    from scripts.unsure import scored

    cases = scored(model, rows).filter(~pl.col("shut")).join(graded(rows), on=INCIDENT_KEY)
    got = people(involved(rows, likely(rows, cases)), DAY, COUNTS_S / 86400, SURE)
    return {what: int(got[what].sum() or 0) for what in ("later", "later_attacks")}


def trust(scorer: Scorer, evidence: pl.LazyFrame, graded: pl.DataFrame, rows: pl.LazyFrame) -> dict:
    """What the comparison on the upload page (CaseStore.agreement) says about the model's next grades. As in the app, the
    model grades each incident of `graded` knowing only the organisation's others, then the later ones (`rows`) knowing them
    all. The organisations are grouped by how often the two agreed, and by how many of the attacks it found; `later` is the
    share of grades it then got right, or of attacks it found (`same_later`: of grades, where few attacks were graded)."""
    def compared(known: pl.DataFrame, rows: pl.LazyFrame) -> pl.DataFrame:
        model = scorer.with_history(evidence.join(known.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY))
        feats, X = model.matrix(rows)
        pred = pl.Series(LABELS).gather(predict_proba(model.model, X).argmax(axis=1))
        same, attack = pl.col("label") == pl.col("pred"), pl.col("label") == TP
        return feats.select("OrgId", "label").with_columns(pred=pred).group_by("OrgId").agg(
            n=pl.len(), same=same.sum(), attacks=attack.sum(), found=(attack & same).sum())

    graded = graded.with_columns(turn=pl.int_range(pl.len()).over("OrgId"))
    turns = [graded.filter(pl.col("turn") == i) for i in range(graded["turn"].max() + 1)]
    own = pl.concat([compared(graded.join(one, on=INCIDENT_KEY, how="anti"),
                              evidence.join(one.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY)) for one in turns])
    orgs = own.group_by("OrgId").sum().join(compared(graded, rows), on="OrgId", suffix="_later")

    def group(orgs: pl.DataFrame, hits: str, of: str, **which) -> dict:
        total = int(orgs[f"{of}_later"].sum())
        return which | {"organisations": orgs.height, of: total, "later": round(orgs[f"{hits}_later"].sum() / max(total, 1), 4)}

    def groups(orgs: pl.DataFrame, hits: str, of: str, limits: tuple) -> list[dict]:
        share = pl.col(hits) / pl.col(of)
        return [group(orgs.filter((share >= low) & (share < high)), hits, of, at_least=low)
                for low, high in zip(limits, (2, *limits))]
    few = orgs.filter(pl.col("attacks") < FEW_ATTACKS)
    return {"graded": len(turns), "agreed": round(orgs["same"].sum() / orgs["n"].sum(), 4),
            "later": group(orgs, "same", "n")["later"], "same": groups(orgs, "same", "n", SAME),
            "found": groups(orgs.filter(pl.col("attacks") >= FEW_ATTACKS), "found", "attacks", FOUND),
            "few_attacks": group(few, "found", "attacks", fewer_than=FEW_ATTACKS)
            | {"same_later": group(few, "same", "n")["later"]}}


def report(scorer: Scorer, evidence: pl.LazyFrame, file: int = FILE, after: int = AFTER) -> dict:
    """`evidence`: the new organisations' rows. `closed`: what the router's threshold would close there without a person
    or the agents; the app does not let it."""
    seen = in_order(evidence)
    later = seen.filter(pl.col("nth").is_between(file, file + after - 1))
    # an organisation's detector numbers are its own, as in the app
    evidence = evidence.with_columns(DetectorId=pl.concat_str("OrgId", pl.lit("/"), "DetectorId"))
    rows = evidence.join(later.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY).collect().lazy()
    first = seen.filter((pl.col("nth") < file) & pl.col("OrgId").is_in(later["OrgId"].unique().implode())).sample(
        fraction=1, shuffle=True, seed=0)

    def of(incidents: pl.DataFrame, k: int) -> pl.LazyFrame:
        graded = incidents.filter(pl.int_range(pl.len()).over("OrgId") < k)
        return evidence.join(graded.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY).collect().lazy()

    def after_grading(incidents: pl.DataFrame, k: int) -> dict:
        return measure(scorer, rows, of(incidents, k))
    return {"organisations": later["OrgId"].n_unique(), "incidents": later.height,
            "attacks": int((later["label"] == TP).sum()),
            "graded": {str(k): after_grading(first, k) for k in (0, *LEARN_AT, file)},
            "graded_harmless_only": {str(k): after_grading(first.filter(pl.col("label") != TP), k) for k in LEARN_AT},
            "approved_before": [settled(scorer.with_history(of(first.sample(fraction=1, shuffle=True, seed=draw), LEARN_AT[-1])), rows)
                                for draw in range(DRAWS)],
            "trust": trust(scorer, evidence, first.filter(pl.int_range(pl.len()).over("OrgId") < LEARN_AT[-1]), rows)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="the model that this recipe trains")
    ap.add_argument("--train", type=Path, default=Path("data/processed/train.parquet"))
    ap.add_argument("--test", type=Path, default=Path("data/processed/test.parquet"))
    a = ap.parse_args()
    train = pl.scan_parquet(a.train)
    both = pl.concat([train, pl.scan_parquet(a.test)], how="diagonal_relaxed")  # the model learns from neither for `new`
    new = [o for o in both.select(pl.col("OrgId").unique()).collect()["OrgId"] if crc32(str(o).encode()) % 5 == 0]
    file = Path("results/phase4/new_customer.json")
    scorer = train_scorer(train.filter(~pl.col("OrgId").is_in(new)))
    out = json.loads(file.read_text()) | {a.version: report(scorer, both.filter(pl.col("OrgId").is_in(new)))}
    file.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
