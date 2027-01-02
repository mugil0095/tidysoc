"""Command line for the crew.

  python -m triagecrew.crew.cli run --org 7 --incident 123     # investigate one incident
  python -m triagecrew.crew.cli list [--status awaiting_approval]
  python -m triagecrew.crew.cli show 7:123
  python -m triagecrew.crew.cli approve 7:123 --as alice --proposal <proposal_id from show>
  python -m triagecrew.crew.cli reject 7:123 --as alice --proposal <proposal_id from show>
"""

import argparse
import json
import os
from pathlib import Path

from triagecrew.crew.graph import TP, NotCounted, build_crew, case_summary, decide, run_case
from triagecrew.crew.store import CaseStore

PROCESSED = Path("data/processed")


def _store():
    from triagecrew.agents.tools import EvidenceStore

    attack = Path("data/attack/enterprise-attack.json")
    from triagecrew.ingest import UPLOADS

    uploads = UPLOADS / "*.parquet" if (UPLOADS / "_empty.parquet").exists() else None  # restore() creates it
    return EvidenceStore(PROCESSED / "evidence_live.parquet", history_path=PROCESSED / "evidence_history.parquet",
                         uploads=uploads,
                         attack_path=attack if attack.exists() else None)


def _evidence(org_id: str):
    """The app's own evidence of one organisation: GUIDE's incidents and what was uploaded, not GUIDE's history."""
    import polars as pl

    from triagecrew.ingest import UPLOADS

    files = [PROCESSED / "evidence_live.parquet", *sorted(UPLOADS.glob("*.parquet"))]  # uploads join as they come
    return pl.scan_parquet(files).filter(pl.col("OrgId").cast(pl.String) == org_id)


def _like_attacks(org_id: str, incidents: list[str], attacks: list[str]) -> dict[str, dict]:
    """{case: the attack} for those of an organisation's `incidents` whose most similar earlier incident of all, graded or not,
    is one of `attacks`, which people found in the app. If another one is as close, nobody has said that it was an attack. What
    began more than a day later stays closed: that is hardly ever an attack (scripts/found_attacks.py).
    shortcut: every answer compares all of an organisation's closed cases again (1 s for 12,000); compare only those that
    share something with the new attack if that gets too slow."""
    import polars as pl

    from triagecrew.similar import SOON, alike, similar_attacks

    if not incidents or not attacks:
        return {}
    org, incident = _evidence(org_id), pl.col("IncidentId").cast(pl.String)
    before = pl.scan_parquet(PROCESSED / "evidence_history.parquet").filter(pl.col("OrgId").cast(pl.String) == org_id)
    earlier = pl.concat([org, before], how="diagonal_relaxed").with_columns(
        IncidentGrade=pl.when(incident.is_in(attacks)).then(pl.lit(TP)).otherwise(pl.lit("not known to be one")))
    return {f"{org_id}:{hit['IncidentId']}": {"attack": f"{org_id}:{hit['IncidentId_other']}", "shared": hit["shared"], "case": True}
            for hit in similar_attacks(alike(org.filter(incident.is_in(incidents)), earlier)).filter(SOON).collect().iter_rows(named=True)}


def _with_all_of(case_id: str, others: list[str]) -> list[str]:
    """Those of the `others`, cases of the same organisation, that involve every device and every account that this one does."""
    import polars as pl

    from triagecrew.data.columns import ACCOUNT_COLS, DEVICE_COLS, INCIDENT_KEY
    from triagecrew.similar import _values

    rows = _evidence(case_id.split(":")[0]).filter(pl.concat_str("OrgId", pl.lit(":"), "IncidentId").is_in([case_id, *others]))
    has = {f"{org}:{incident}": set(values) for org, incident, values in _values(rows, (*DEVICE_COLS, *ACCOUNT_COLS)).group_by(
        INCIDENT_KEY).agg("value").collect().iter_rows()}
    return [other for other in others if has.get(case_id, set()) <= has.get(other, set())]


def _model_info(bundle: Path | None = None):
    """Scores one incident with `bundle` (default TRIAGECREW_MODEL_DIR, else the local Phase 1 MLflow run)."""
    import polars as pl

    from triagecrew.score import load_bundle, load_scorer
    from triagecrew.similar import alike, similar_attacks

    default, results = Path(os.environ.get("TRIAGECREW_MODEL_DIR", "models/phase1")), Path("results/phase1")
    if bundle is None and not default.exists():  # a local run before scripts/export_model.py
        scorer = load_scorer(results, json.loads((results / "metrics.json").read_text())["mlflow_run_id"])
    else:
        scorer = load_bundle(bundle or default)

    def info(key, features=False, grades=None):
        """`features`: also what only the worker needs: the model's inputs (for drift), `linked`, the organisation's other
        incidents that share an alert with this one, and `similar_attack`, if the model sees no attack but the most similar
        earlier incident was one (similar.py). They stay out of the crew's evidence pack.
        `grades`: {incident: grade} of an organisation the model was not trained on (CaseStore.history). They are its
        history, and the agents look at every incident there: even with 20 of them the model alone would close more
        real attacks than the router's 1% limit (scripts/new_customer.py)."""
        incident = pl.col("IncidentId").cast(pl.String)
        org = _evidence(key[0])
        model, own, graded = scorer, {}, pl.scan_parquet(PROCESSED / "evidence_history.parquet")
        if grades is not None:
            graded = org.filter(incident.is_in(list(grades))).with_columns(
                IncidentGrade=incident.replace_strict(grades, return_dtype=pl.String))
            model, own = scorer.with_history(graded), {"own_grades": len(grades)}
        row = model.score(org.filter(incident == key[1]), shap_k=5, features=features).row(0, named=True)
        if own:
            row["route"] = "crew"
        out = {k: row[k] for k in ("p_TP", "p_BP", "p_FP", "pred", "top_features", "route")} | {
            "note": "LightGBM score; route: " + row["route"]} | own
        if features:
            alert = ["AlertId", "DetectorId"]  # an uploader's own alert ids may be unique for one detector only
            linked = org.filter(incident != key[1]).join(org.filter(incident == key[1]).select(alert), on=alert, how="semi")
            out |= {"features": row["features"], "linked": [
                f"{key[0]}:{i}" for i in linked.select(incident.unique().sort()).collect()["IncidentId"]]}
            if row["pred"] != TP:
                graded = graded.filter(pl.col("OrgId").cast(pl.String) == key[0])
                for hit in similar_attacks(alike(org.filter(incident == key[1]), graded)).collect().iter_rows(named=True):
                    out["similar_attack"] = {"attack": f"{key[0]}:{hit['IncidentId_other']}", "shared": hit["shared"]}
        return out
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="triagecrew.crew.cli")
    ap.add_argument("--home", type=Path, default=Path("data/crew"), help="case and checkpoint files")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--org", required=True)
    r.add_argument("--incident", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--status")
    sub.add_parser("show").add_argument("case_id")
    for name in ("approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("case_id")
        p.add_argument("--as", dest="approver", required=True)
        p.add_argument("--proposal", required=True, help="the proposal_id that `show` printed: what you decide on")
    a = ap.parse_args(argv)

    a.home.mkdir(parents=True, exist_ok=True)
    db = os.environ.get("DATABASE_URL")  # Postgres in Compose; SQLite files under --home otherwise
    cases = CaseStore(db or a.home / "cases.db")
    if a.cmd == "list":
        for c in cases.list_cases(a.status):
            print(f"{c['case_id']:>16}  {c['status']:<18} {c['reason'] or ''}")
        return 0
    if a.cmd == "show":
        print(json.dumps(case_summary(cases, a.case_id), indent=2, default=str))
        return 0
    if a.cmd == "run":
        from triagecrew.guardrails.input import DEFAULT_GUARD_MODEL, LocalClassifier, PromptGuard
        from triagecrew.llm.client import build_llm_from_env

        guard, info = PromptGuard(LocalClassifier(os.environ.get("GUARD_MODEL", DEFAULT_GUARD_MODEL))), _model_info()
        graph = build_crew(_store(), cases, build_llm_from_env(), guard, lambda key: info(key, **cases.history(key)),
                           db or a.home / "checkpoints.db")
        print(run_case(graph, cases, (a.org, a.incident)))
        return 0
    # approve / reject resume at the approval step, which needs no LLM, guard or model
    graph = build_crew(None, cases, None, None, None, db or a.home / "checkpoints.db")
    try:
        print(decide(graph, cases, a.case_id, a.approver, approve=a.cmd == "approve", seen=a.proposal))
    except NotCounted as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
