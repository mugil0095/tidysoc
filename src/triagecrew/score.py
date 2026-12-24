"""Score incidents with a saved Phase 1 run: the same vocabularies, encoders, columns, model,
SHAP explanations and router threshold the pipeline used."""

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import mlflow
import numpy as np
import polars as pl

from triagecrew.data.columns import INCIDENT_KEY, LABELS
from triagecrew.features.encoding import _SHORT, SMOOTHING, _names, _table, by_value
from triagecrew.features.incident import build_incident_features
from triagecrew.model.explain import top_shap_features
from triagecrew.model.train import feature_matrix, predict_proba
from triagecrew.router.threshold import route


def _apply_saved_encoder(df: pl.DataFrame, col: str, enc: dict) -> pl.DataFrame:
    names = _names(col)
    keys = list(enc["table"])
    table = pl.DataFrame(
        {"_k": keys} | {n: [enc["table"][k][n] for k in keys] for n in names},
        schema={"_k": pl.String} | {n: pl.Float64 for n in names},
    )
    out = df.with_columns(_k=pl.col(col).cast(pl.String)).join(table, on="_k", how="left")
    return out.drop("_k").with_columns(
        pl.col(n).fill_null(enc["prior"][c]) for c, n in zip(_SHORT, names)
    )


@dataclass
class Scorer:
    vocabs: dict
    columns: list[str]
    encoders: dict
    threshold: float
    model: object
    raw_model: object

    def with_history(self, graded: pl.LazyFrame) -> "Scorer":
        """The same model for an organisation it was not trained on. `graded`, the evidence of the incidents people
        graded there (IncidentGrade), counts the way training data did. Nothing else does: a detector number that
        training knows too is another product's detector."""
        feats, _ = build_incident_features(graded, self.vocabs)
        return replace(self, encoders={col: {"prior": enc["prior"], "table": by_value(
            _table(feats, col, "label", SMOOTHING, enc["prior"]), col)} for col, enc in self.encoders.items()})

    def matrix(self, evidence: pl.LazyFrame) -> tuple[pl.DataFrame, np.ndarray]:
        """Incident features and the model's input matrix (columns in `self.columns` order)."""
        feats, _ = build_incident_features(evidence, self.vocabs)
        for col, enc in self.encoders.items():
            feats = _apply_saved_encoder(feats, col, enc)
        return feats, feature_matrix(feats, self.columns)[0]

    def routes(self, evidence: pl.LazyFrame, feats: pl.DataFrame, proba: np.ndarray) -> list[str]:
        """The route of each row of `feats`. An incident with several detectors takes the fast path only if the rows of
        each detector, scored alone, would too: else a few noisy alerts in the same incident hide a real attack
        (scripts/stress.py measures it)."""
        def by_threshold(p: np.ndarray) -> list[str]:
            return [route(tp, LABELS[i], self.threshold) for tp, i in zip(p[:, 0], p.argmax(axis=1))]

        out = feats.select(INCIDENT_KEY).with_columns(route=pl.Series(by_threshold(proba), dtype=pl.String))
        mixed = out.filter((pl.col("route") == "fast_path") & (feats["n_detectors"] > 1)).select(INCIDENT_KEY)
        if mixed.height:
            parts, X = self.matrix(evidence.join(mixed.lazy(), on=INCIDENT_KEY).with_columns(
                IncidentId=pl.struct("IncidentId", "DetectorId")))
            alone = parts.select("OrgId", pl.col("IncidentId").struct.field("IncidentId")).with_columns(
                route=pl.Series(by_threshold(predict_proba(self.model, X))))
            risky = alone.filter(pl.col("route") == "crew").select(pl.struct(INCIDENT_KEY)).to_series()
            out = out.with_columns(route=pl.when(pl.struct(INCIDENT_KEY).is_in(risky.implode()))
                                   .then(pl.lit("crew")).otherwise("route"))
        return out["route"].to_list()

    def score(self, evidence: pl.LazyFrame, shap_k: int = 3, features: bool = False) -> pl.DataFrame:
        feats, X = self.matrix(evidence)
        proba = predict_proba(self.model, X)
        pred = np.asarray(LABELS)[proba.argmax(axis=1)]
        reasons = top_shap_features(self.raw_model, X, self.columns, k=shap_k)
        return feats.select(*INCIDENT_KEY, "label", "n_alerts").with_columns(
            pl.Series("p_TP", proba[:, 0]),
            pl.Series("p_BP", proba[:, 1]),
            pl.Series("p_FP", proba[:, 2]),
            pl.Series("pred", pred),
            pl.Series("route", self.routes(evidence, feats, proba), dtype=pl.String),
            pl.Series("top_features", [[f"{n} ({v:+.2f})" for n, v in r] for r in reasons]),
            *([pl.Series("features", X.tolist())] if features else []),
        )


def _scorer(pre: Path, load) -> Scorer:
    return Scorer(
        vocabs=json.loads((pre / "vocabs.json").read_text()),
        columns=json.loads((pre / "feature_columns.json").read_text()),
        encoders={
            p.stem.removeprefix("encoder_"): json.loads(p.read_text())
            for p in sorted(pre.glob("encoder_*.json"))
        },
        threshold=json.loads((pre / "router_threshold.json").read_text())["threshold"],
        model=load("lgbm"),
        raw_model=load("lgbm_raw"),
    )


def load_scorer(results_dir: Path, run_id: str, tracking_uri: str = "sqlite:///mlflow.db") -> Scorer:
    mlflow.set_tracking_uri(tracking_uri)
    return _scorer(Path(results_dir) / "preprocessing", lambda name: mlflow.sklearn.load_model(f"runs:/{run_id}/{name}"))


def load_bundle(bundle: Path) -> Scorer:
    """Portable model folder written by scripts/export_model.py: no MLflow database or absolute paths."""
    bundle = Path(bundle)
    return _scorer(bundle / "preprocessing", lambda name: mlflow.sklearn.load_model(str(bundle / name)))


def register_bundles(cases, root: Path = Path("models"), bootstrap: Path | None = None) -> None:
    """Tells the registry about every bundle shipped under `root` (a folder with model.json; a version's folder
    never changes). With no production model yet, `bootstrap` (TRIAGECREW_MODEL_DIR, default models/phase1)
    becomes production; the others become candidates, which only an admin can promote."""
    bootstrap = Path(bootstrap or os.environ.get("TRIAGECREW_MODEL_DIR", "models/phase1"))
    known = {m["version"]: Path(m["path"]).resolve() for m in cases.models()}
    for card_file in sorted(Path(root).glob("*/model.json")):
        version, folder = json.loads(card_file.read_text())["version"], card_file.parent.resolve()
        if known.setdefault(version, folder) != folder:
            raise ValueError(f"two model folders claim version {version}: {known[version]} and {folder}")
    if cases.production() is None:
        card = json.loads((bootstrap / "model.json").read_text())
        if not cases.register_model(card["version"], bootstrap.as_posix(), card.get("metrics", {}), "production"):
            cases.set_production(card["version"], "bootstrap")
    for card_file in sorted(Path(root).glob("*/model.json")):
        card = json.loads(card_file.read_text())
        cases.register_model(card["version"], card_file.parent.as_posix(), card.get("metrics", {}))


def check_golden(model_info, golden: dict[str, float], tol: float = 1e-4) -> None:
    """Re-scores incidents whose p(TP) was recorded at export; a different library version (scikit-learn,
    LightGBM, numpy) can change the scores silently, which would mis-route incidents."""
    off = {k: (want, model_info(tuple(k.split(":")))["p_TP"]) for k, want in golden.items()}
    off = {k: (w, g) for k, (w, g) in off.items() if abs(w - g) > tol}
    if off:
        raise RuntimeError("model scores differ from training (library versions?): "
                           + ", ".join(f"{k} expected {w:.4f} got {g:.4f}" for k, (w, g) in off.items()))
