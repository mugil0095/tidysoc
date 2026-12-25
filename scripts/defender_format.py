"""Does Microsoft Defender's format carry all that the model needs? GUIDE's incidents are written the way Microsoft Graph
returns them, read back by the importer (triagecrew.defender), and graded before and after.

  python -m scripts.defender_format      # about 4 min -> results/phase4/defender_format.json, then scripts/write_results.py
"""

import argparse
import json
from pathlib import Path

import polars as pl

from triagecrew.data.columns import INCIDENT_KEY, LABELS, MISSING_IDS
from triagecrew.defender import EVIDENCE
from triagecrew.ingest import MAX_ROWS, parse_upload
from triagecrew.model.metrics import evaluate
from triagecrew.model.train import predict_proba
from triagecrew.score import Scorer, load_bundle

KINDS = {entity: (kind, columns) for kind, (entity, columns) in EVIDENCE.items()}


def _name(value: str | None) -> str | None:
    """Defender's spelling of GUIDE's values: NoThreatsFound -> noThreatsFound."""
    return value and value[0].lower() + value[1:]


def as_defender(rows: list[dict]) -> bytes:
    """GUIDE's rows as Microsoft Graph's answer to /security/incidents?$expand=alerts."""
    incidents = {}
    for r in rows:
        alert = {"id": str(r["AlertId"]), "incidentId": str(r["IncidentId"]), "detectorId": str(r["DetectorId"]),
                 "title": str(r["AlertTitle"]), "category": r["Category"], "createdDateTime": r["Timestamp"],
                 "mitreTechniques": r["MitreTechniques"].split(";") if r["MitreTechniques"] else [],
                 "threatFamilyName": r["ThreatFamily"]}
        alerts = incidents.setdefault(r["IncidentId"], {})
        kind, columns = KINDS.get(r["EntityType"], (_name(r["EntityType"]), {}))
        evidence = {"@odata.type": f"#microsoft.graph.security.{kind}Evidence",
                    "roles": [_name(r["Roles"])] if r["Roles"] else [],
                    "verdict": _name(r["LastVerdict"]) or "unknown", "antiSpamDirection": _name(r["AntispamDirection"])}
        for column, places in columns.items():
            if str(r[column]) not in ("None", MISSING_IDS.get(column)):
                *way, last = places.split()[0].split(".")
                at = evidence
                for name in way:
                    at = at.setdefault(name, {})
                at[last] = str(r[column])
        alerts.setdefault(json.dumps(alert), alert | {"evidence": []})["evidence"].append(evidence)
    return json.dumps({"value": [{"id": i, "alerts": list(alerts.values())} for i, alerts in incidents.items()]}).encode()


def report(scorer: Scorer, evidence: pl.DataFrame) -> dict:
    def graded(rows: pl.DataFrame):
        feats, X = scorer.matrix(rows.lazy())
        p = predict_proba(scorer.model, X)
        return feats, p, scorer.routes(rows.lazy(), feats, p)
    back = pl.concat([parse_upload(as_defender(rows.to_dicts()), org) for (org, _), rows in evidence.group_by(INCIDENT_KEY)])
    (feats, p, routes), (feats_back, p_back, routes_back) = graded(evidence), graded(back)
    assert feats.select(INCIDENT_KEY).equals(feats_back.select(INCIDENT_KEY))
    known = feats["label"].is_not_null().to_numpy()
    f1 = [round(evaluate(feats["label"].to_numpy()[known], x[known], list(LABELS))["macro_f1"], 4) for x in (p, p_back)]
    return {"incidents": feats.height, "rows": evidence.height,
            "same_grade": round(float((p.argmax(1) == p_back.argmax(1)).mean()), 5),
            "same_route": round(sum(a == b for a, b in zip(routes, routes_back)) / feats.height, 5),
            "macro_f1": dict(zip(("before", "after"), f1))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=Path("data/processed/test.parquet"))
    ap.add_argument("--model", type=Path, default=Path("models/v3"))
    ap.add_argument("--incidents", type=int, default=20_000)
    a = ap.parse_args()
    test = pl.scan_parquet(a.test)
    fits = test.group_by(INCIDENT_KEY).len().filter(pl.col("len") <= MAX_ROWS).sort(INCIDENT_KEY).collect()
    picked = fits.sample(a.incidents, seed=7)
    out = report(load_bundle(a.model), test.join(picked.lazy(), on=INCIDENT_KEY, how="semi").collect())
    Path("results/phase4/defender_format.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
