"""The dashboard and the alert rules may only name series the app really exposes, and every runbook must exist."""
import json
import re
from pathlib import Path

import numpy as np
import yaml
from fastapi.testclient import TestClient

from triagecrew.api.app import create_app
from triagecrew.drift import profile

ROOT = Path(__file__).resolve().parent.parent
MON = ROOT / "deploy" / "monitoring"
ALERTS = yaml.safe_load((MON / "alerts.yml").read_text())["groups"]


def exposed_names(env, monkeypatch):
    """Every series name in the app's real /metrics output, drift series included."""
    monkeypatch.setenv("METRICS_TOKEN", "t")
    graph, cases, _ = env([])
    ref = profile(np.zeros((10, 1)), ["TruePositive"] * 10, ["n_alerts"])
    cases.register_model("v1", "models/phase1", {}, stage="production")
    client = TestClient(create_app(cases, graph, drift_reference=lambda m: ref))
    text = client.get("/metrics", headers={"Authorization": "Bearer t"}).text
    return {m.group(1) for m in re.finditer(r"^(?:# TYPE )?(triagecrew_\w+)", text, re.M)}


def used_names(text):
    return set(re.findall(r"triagecrew_\w+", text))


def histogram_series(names):  # a histogram's TYPE line names the family; its samples add these suffixes
    return names | {f"{n}{s}" for n in names for s in ("_bucket", "_sum", "_count")}


def test_dashboard_and_alerts_use_only_exposed_series(env, monkeypatch):
    json.loads((MON / "dashboard.json").read_text())  # parses
    known = histogram_series(exposed_names(env, monkeypatch))
    used = used_names((MON / "dashboard.json").read_text()) | used_names((MON / "alerts.yml").read_text())
    assert len(used) >= 8 and {"triagecrew_worker_stage", "triagecrew_cases_escalated"} <= used
    assert used <= known, sorted(used - known)


def test_every_runbook_exists():
    rules = [r for g in ALERTS for r in g["rules"]]
    assert rules
    for r in rules:
        assert (ROOT / r["annotations"]["runbook"]).is_file(), r["alert"]


def test_every_runbook_names_its_alerts():
    for g in ALERTS:
        for r in g["rules"]:
            assert r["alert"] in (ROOT / r["annotations"]["runbook"]).read_text(), r["alert"]


def test_job_selector_substitution_patterns_still_occur():
    # main.tf swaps these exact texts for Grafana Cloud's label; if the quoting changes, replace() would silently do nothing
    assert 'job="triagecrew"' in (MON / "alerts.yml").read_text()
    assert 'job=\\"triagecrew\\"' in (MON / "dashboard.json").read_text()


def test_one_drift_value_alone_never_alerts():
    # /metrics computes drift at most once an hour, so a single value lasts that long
    [rule] = [r for g in ALERTS for r in g["rules"] if r["alert"] == "Drift"]
    assert rule["for"] == "2h"
