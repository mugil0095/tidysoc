"""How the shipped models do on organisations they never saw in training: the test split, split by whether the organisation is
in the model's own table of training organisations.

  python -m scripts.new_orgs      # about 5 min -> results/phase4/new_orgs.json, then scripts/write_results.py
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

from scripts.stress import closed
from triagecrew.data.columns import LABELS, TP
from triagecrew.model.metrics import evaluate
from triagecrew.score import load_bundle


def split_report(df: pl.DataFrame, proba: np.ndarray, known: set[str]) -> dict:
    """`df` and `proba`: one row per incident, as from `closed`."""
    seen = df["OrgId"].cast(pl.String).is_in(list(known)).to_numpy()
    out = {}
    for name, mask in (("known", seen), ("new", ~seen)):
        part = df.filter(mask)
        attacks, e = part.filter(pl.col("label") == TP), evaluate(part["label"].to_numpy(), proba[mask], list(LABELS))
        out[name] = {"organisations": part["OrgId"].n_unique(), "incidents": part.height, "real_attacks": attacks.height,
                     "macro_f1": e["macro_f1"], "tp_missed_rate": e["tp_missed_rate"],
                     "autoclosed_share": part["in_use"].mean(), "tp_autoclosed_rate": attacks["in_use"].mean()}
    return out


if __name__ == "__main__":
    report = {}
    for card in sorted(Path("models").glob("*/model.json")):
        scorer = load_bundle(card.parent)
        report[json.loads(card.read_text())["version"]] = split_report(
            *closed(scorer, pl.scan_parquet("data/processed/test.parquet")), set(scorer.encoders["OrgId"]["table"]))
    Path("results/phase4/new_orgs.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
