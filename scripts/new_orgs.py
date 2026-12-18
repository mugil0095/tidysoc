"""How production does on organisations it never saw in training: the test predictions saved by the pipeline, split by
whether the organisation is in the model's own table of training organisations.

  python -m scripts.new_orgs      # -> results/phase1/new_orgs.json, then scripts/write_results.py
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

from triagecrew.data.columns import LABELS, TP
from triagecrew.model.metrics import evaluate
from triagecrew.router.threshold import router_report

R = Path("results/phase1")


def split_report(proba: pl.DataFrame, known: set[str], threshold: float) -> dict:
    """`proba`: OrgId, label, pred and one p_ column per grade, one row per incident."""
    seen = proba["OrgId"].cast(pl.String).is_in(list(known))
    out = {}
    for name, part in (("known", proba.filter(seen)), ("new", proba.filter(~seen))):
        p = part.select("p_TP", "p_BP", "p_FP").to_numpy()
        e = evaluate(part["label"].to_numpy(), p, list(LABELS))
        r = router_report(p[:, 0], (part["label"] == TP).to_numpy(), (part["pred"] == TP).to_numpy(), threshold)
        out[name] = {"organisations": part["OrgId"].n_unique(), "incidents": part.height,
                     "real_attacks": int(np.sum(part["label"].to_numpy() == TP)), "macro_f1": e["macro_f1"],
                     "tp_missed_rate": e["tp_missed_rate"], "autoclosed_share": r["autoclosed_share"],
                     "tp_autoclosed_rate": r["tp_autoclosed_rate"]}
    return out


if __name__ == "__main__":
    pre = R / "preprocessing"
    known = set(json.loads((pre / "encoder_OrgId.json").read_text())["table"])
    threshold = json.loads((R / "router.json").read_text())["test"]["threshold"]
    report = split_report(pl.read_parquet(R / "test_proba.parquet"), known, threshold)
    (R / "new_orgs.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
