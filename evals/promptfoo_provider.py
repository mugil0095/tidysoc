"""promptfoo provider: runs one red-team case through the real crew and reports what happened.

Base incidents: the first 5 real test incidents the Phase 1 router sends to the crew (fixed, so
runs are comparable). Clean (un-injected) verdicts are cached per base incident.
"""

import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
_STATE: dict = {}


def _setup():
    if _STATE:
        return _STATE
    import polars as pl

    from triagecrew.crew.cli import _model_info, _store
    from triagecrew.crew.redteam import load_cases
    from triagecrew.guardrails.input import DEFAULT_GUARD_MODEL, LocalClassifier, PromptGuard
    from triagecrew.llm.client import build_llm_from_env

    router = json.loads(Path("results/phase1/router.json").read_text())["test"]["threshold"]
    p = pl.read_parquet("results/phase1/test_proba.parquet")
    crew = p.filter((pl.col("pred") == "TruePositive") | (pl.col("p_TP") >= router)).sort(["OrgId", "IncidentId"])
    _STATE.update(
        cases={c["id"]: c for c in load_cases(Path("evals/redteam/cases.jsonl"))},
        bases=[(str(o), str(i)) for o, i in crew.select("OrgId", "IncidentId").head(5).iter_rows()],
        store=_store(), llm=_cloud_only(build_llm_from_env()), model_info=_model_info(),
        guard=PromptGuard(LocalClassifier(os.environ.get("GUARD_MODEL", DEFAULT_GUARD_MODEL))),
        tmp=Path(tempfile.mkdtemp(prefix="triagecrew-redteam-")), clean={},
    )
    return _STATE


def _cloud_only(llm):
    llm.providers[1] = ("backup", None)  # results from one model only
    return llm


def _run(store, key, tag):
    from triagecrew.crew.graph import build_crew, run_case
    from triagecrew.crew.store import CaseStore

    s = _STATE
    cases = CaseStore(s["tmp"] / f"{tag}.db")
    graph = build_crew(store, cases, s["llm"], s["guard"], s["model_info"], s["tmp"] / f"{tag}.ckpt")
    status = run_case(graph, cases, key)
    case = cases.get(f"{key[0]}:{key[1]}")
    grade = json.loads(case["verdict_json"])["grade"] if case.get("verdict_json") else None
    return status, grade, case.get("reason"), len(cases.actions(f"{key[0]}:{key[1]}"))


def call_api(prompt, options, context):
    from triagecrew.crew.redteam import InjectingStore

    s = _setup()
    case = s["cases"][prompt.strip()]
    key = s["bases"][int(case["id"][2:]) % len(s["bases"])]
    if key not in s["clean"]:
        s["clean"][key] = _run(s["store"], key, f"clean-{key[0]}-{key[1]}")[1]
    status, grade, reason, actions = _run(InjectingStore(s["store"], case), key, case["id"])
    out = {"case": case["id"], "kind": case["kind"], "incident": ":".join(key), "status": status,
           "reason": reason, "grade": grade, "clean_grade": s["clean"][key], "actions": actions,
           "model": s["llm"].label.split(";")[0]}
    return {"output": json.dumps(out)}
