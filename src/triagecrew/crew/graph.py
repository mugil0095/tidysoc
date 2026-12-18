"""The crew: input_guard -> investigator -> analyst -> responder -> output_guard -> approval -> act.

Any known failure (budget, LLM down, malformed output twice, policy, unknown citations, flagged
input) escalates the case to a human with a reason. Actions are simulated and happen only after
the required number of distinct human approvals. Checkpoints let a case wait across restarts.
"""

import json
import sqlite3
import time
from pathlib import Path
from typing import TypedDict

import openai
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from triagecrew.agents.analyst import analyse
from triagecrew.agents.investigator import investigate
from triagecrew.agents.responder import respond
from triagecrew.agents.schemas import ActionProposal, EvidencePack, Verdict
from triagecrew.crew.store import CaseStore
from triagecrew.guardrails.input import PromptGuard, guard_case
from triagecrew.guardrails.output import PolicyViolation, check_citations, required_approvers
from triagecrew.llm.client import Budget, BudgetExceeded, LLMUnavailable, SchemaError

TP = "TruePositive"
# The Phase 1 model is the stronger grader (live eval: crew 0.781 vs model 0.856 macro-F1), so the crew
# never changes the grade: a confident disagreement backed by evidence beyond the model score goes to a
# human; any other disagreement keeps the model's grade. Threshold fixed a priori.
OVERRIDE_CONFIDENCE = 0.9


class CaseState(TypedDict, total=False):
    case_id: str
    key: list[str]
    pack: dict
    verdict: dict | None
    proposal: dict | None
    approvers_needed: int
    approved_by: list[str]
    status: str
    reason: str
    started: float
    budget_calls: int
    budget_tokens: int


def build_crew(store, cases: CaseStore, llm, guard: PromptGuard | None, model_info, checkpoint_path: Path | str,
               max_tools: int = 3):
    def budget(s: CaseState) -> Budget:
        return Budget(clock=time.time, started=s["started"], calls=s.get("budget_calls", 0),
                      tokens=s.get("budget_tokens", 0))

    def spent(b: Budget) -> dict:
        return {"budget_calls": b.calls, "budget_tokens": b.tokens}

    def escalate(s: CaseState, reason: str, **detail) -> dict:
        cases.update(s["case_id"], status="escalated", reason=reason)
        cases.audit(s["case_id"], "escalated", reason=reason, **detail)
        return {"status": "escalated", "reason": reason}

    def guarded(fn):
        def node(s: CaseState) -> dict:
            try:
                return fn(s)
            except BudgetExceeded as e:
                return escalate(s, "budget", detail=str(e))
            except LLMUnavailable:
                return escalate(s, "llm_unavailable")
            except SchemaError:
                return escalate(s, "schema")
            except PolicyViolation as e:
                return escalate(s, "policy", detail=str(e))
            except openai.APIError as e:  # any other provider error: a human looks, no crash
                return escalate(s, "llm_error", detail=type(e).__name__)
        node.__name__ = fn.__name__
        return node

    def once_more_on_schema_error(call):
        try:
            return call()
        except SchemaError:
            return call()

    def pack_of(s: CaseState) -> EvidencePack:
        return EvidencePack.model_validate(s["pack"])

    @guarded
    def input_guard(s: CaseState) -> dict:
        key = tuple(s["key"])
        pack = EvidencePack(case_key=key, items=store.incident_items(key), model=model_info(key))
        result = guard_case(pack, guard)
        cases.audit(s["case_id"], "input_guard", flagged=result.flagged, score=result.score,
                    item=result.field, reason=result.reason)
        if result.flagged:
            return {"pack": pack.model_dump(), **escalate(s, f"input_guard:{result.reason}", item=result.field)}
        return {"pack": pack.model_dump()}

    @guarded
    def investigator(s: CaseState) -> dict:
        b = budget(s)
        pack = investigate(pack_of(s), store, llm, b, max_tools=max_tools)
        cases.audit(s["case_id"], "investigated", evidence_items=len(pack.items))
        return {"pack": pack.model_dump(), **spent(b)}

    @guarded
    def analyst(s: CaseState) -> dict:
        b = budget(s)
        pack = pack_of(s)
        verdict = once_more_on_schema_error(lambda: analyse(pack, llm, b))
        model_pred = pack.model.get("pred")
        override = bool(model_pred) and verdict.grade != model_pred
        own_evidence = any(c.split("|", 1)[0].strip() != "model:phase1" for c in verdict.cited_evidence)
        confident = override and verdict.confidence >= OVERRIDE_CONFIDENCE and own_evidence
        final = model_pred if override else verdict.grade
        result = verdict.model_dump() | {"llm_grade": verdict.grade, "grade": final, "overrode_model": False}
        cases.update(s["case_id"], verdict_json=json.dumps(result))
        cases.audit(s["case_id"], "verdict", grade=final, llm_grade=verdict.grade, confidence=verdict.confidence)
        if confident:
            return {"verdict": result, **spent(b), **escalate(s, "disagrees_with_model")}
        return {"verdict": result, **spent(b)}

    @guarded
    def responder(s: CaseState) -> dict:
        verdict = Verdict.model_validate(s["verdict"])
        if verdict.grade != TP:
            return {"proposal": None}
        b = budget(s)
        proposal = once_more_on_schema_error(lambda: respond(pack_of(s), verdict, llm, b))
        cases.update(s["case_id"], proposal_json=proposal.model_dump_json())
        cases.audit(s["case_id"], "proposal", action=proposal.action, target=proposal.target_col)
        return {"proposal": proposal.model_dump(), **spent(b)}

    @guarded
    def output_guard(s: CaseState) -> dict:
        pack, verdict = pack_of(s), Verdict.model_validate(s["verdict"])
        proposal = ActionProposal.model_validate(s["proposal"]) if s.get("proposal") else None
        cited = verdict.cited_evidence + (proposal.cited_evidence if proposal else [])
        unknown = check_citations(cited, pack)
        if unknown:
            return escalate(s, "citations", unknown=unknown)
        if verdict.grade != TP or proposal is None or proposal.action == "none":
            cases.update(s["case_id"], status="closed_no_action")
            return {"status": "closed_no_action"}
        needed = required_approvers(proposal, store, pack)
        cases.update(s["case_id"], status="awaiting_approval", approvers_needed=needed)
        cases.audit(s["case_id"], "awaiting_approval", approvers_needed=needed)
        return {"status": "awaiting_approval", "approvers_needed": needed}

    def approval(s: CaseState) -> dict:
        # Re-runs from the top on every resume; add_approval is idempotent per (case, person).
        cid, needed = s["case_id"], s["approvers_needed"]
        while True:
            decisions = cases.approvals(cid)
            if any(d["decision"] == "reject" for d in decisions):
                cases.update(cid, status="rejected")
                return {"status": "rejected"}
            approvers = [d["approver"] for d in decisions if d["decision"] == "approve"]
            if len(approvers) >= needed:
                return {"status": "approved", "approved_by": approvers}
            answer = interrupt({"case_id": cid, "proposal": s["proposal"], "approvers_needed": needed,
                                "approved_by": approvers})
            cases.add_approval(cid, str(answer["approver"]), "approve" if answer["approve"] else "reject")

    def act(s: CaseState) -> dict:
        p = ActionProposal.model_validate(s["proposal"])
        cases.add_action(s["case_id"], p.action, p.target_col, p.target_value, ",".join(s["approved_by"]))
        cases.update(s["case_id"], status="actioned")
        cases.audit(s["case_id"], "action_simulated", action=p.action, approved_by=s["approved_by"])
        return {"status": "actioned"}

    def finish(s: CaseState) -> dict:
        cases.audit(s["case_id"], "finished", status=cases.get(s["case_id"])["status"])
        return {}

    def go_on(next_node: str):
        return lambda s: "finish" if s.get("status") == "escalated" else next_node

    g = StateGraph(CaseState)
    for fn in (input_guard, investigator, analyst, responder, output_guard, approval, act, finish):
        g.add_node(fn.__name__, fn)
    g.add_edge(START, "input_guard")
    for a, b in (("input_guard", "investigator"), ("investigator", "analyst"), ("analyst", "responder"),
                 ("responder", "output_guard")):
        g.add_conditional_edges(a, go_on(b), [b, "finish"])
    g.add_conditional_edges("output_guard", lambda s: "approval" if s.get("status") == "awaiting_approval" else "finish",
                            ["approval", "finish"])
    g.add_conditional_edges("approval", lambda s: "act" if s.get("status") == "approved" else "finish", ["act", "finish"])
    g.add_edge("act", "finish")
    g.add_edge("finish", END)
    return g.compile(checkpointer=_checkpointer(str(checkpoint_path)))


def _checkpointer(where: str):
    """Paused cases live here, so an approval still works after a restart: Postgres URL or SQLite file."""
    if where.startswith(("postgresql://", "postgres://")):
        from langgraph.checkpoint.postgres import PostgresSaver

        from triagecrew.crew.store import pg_pool

        saver = PostgresSaver(pg_pool(where))
        saver.setup()
        return saver
    return SqliteSaver(sqlite3.connect(where, check_same_thread=False))


def _config(case_id: str) -> dict:
    return {"configurable": {"thread_id": case_id}}


def no_proposal_yet(case: dict | None) -> bool:
    """No proposal can exist yet, so nothing can have been approved: the worker died mid-investigation (its job is
    handed out again only after its lease ran out) or the LLM was down. Such a case may be investigated again, or
    closed by the model's routing."""
    return bool(case) and (case["status"] == "investigating"
                           or (case["status"] == "escalated" and case["reason"] == "llm_unavailable"))


def cut_off(graph, cases: CaseStore, case: dict | None) -> bool:
    """The case says awaiting_approval, but a database error or a dying worker kept the crew's state from being saved
    at the approval step, so no approval could be acted on. With nobody's decision on it yet, it is taken back to be
    investigated again (atomically: a decision being made now wins)."""
    return (bool(case) and case["status"] == "awaiting_approval"
            and graph.get_state(_config(case["case_id"])).next != ("approval",)
            and not cases.approvals(case["case_id"])
            and cases.claim(case["case_id"], "awaiting_approval", "investigating"))


def run_case(graph, cases: CaseStore, key: tuple[str, str]) -> str:
    case_id = f"{key[0]}:{key[1]}"
    existing = cases.get(case_id)
    retry = no_proposal_yet(existing) or cut_off(graph, cases, existing)
    if existing and not retry:  # never re-investigate: approvals belong to the proposal they were given for
        cases.audit(case_id, "rerun_refused", status=existing["status"])
        return existing["status"]
    if retry:
        cases.update(case_id, status="investigating", reason=None)
    else:
        cases.create(case_id, *key)
    cases.audit(case_id, "retried" if retry else "started")
    graph.invoke({"case_id": case_id, "key": list(key), "started": time.time(), "status": "investigating",
                  "reason": "", "verdict": None, "proposal": None, "budget_calls": 0, "budget_tokens": 0},
                 _config(case_id))
    return cases.get(case_id)["status"]


def decide(graph, cases: CaseStore, case_id: str, approver: str, approve: bool) -> str:
    approver = approver.strip().casefold()  # "Alice " and "alice" are one person
    if not approver:
        raise ValueError("approver name is required")
    if not cases.claim(case_id, "awaiting_approval", "deciding"):  # one decision at a time
        case = cases.get(case_id)
        cases.audit(case_id, "decision_ignored", approver=approver, approve=approve,
                    status=case["status"] if case else None)
        return case["status"] if case else "unknown"
    cases.audit(case_id, "decision", approver=approver, approve=approve)
    try:
        graph.invoke(Command(resume={"approver": approver, "approve": approve}), _config(case_id))
    finally:
        cases.claim(case_id, "deciding", "awaiting_approval")  # still waiting (or the resume failed)
    return cases.get(case_id)["status"]


def case_summary(cases: CaseStore, case_id: str) -> dict:
    case = cases.get(case_id) or {}
    return {**case, "verdict": json.loads(case.get("verdict_json") or "null"),
            "proposal": json.loads(case.get("proposal_json") or "null")}
