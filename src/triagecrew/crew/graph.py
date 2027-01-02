"""The crew: input_guard -> investigator -> analyst -> responder -> output_guard -> approval -> act.

Any known failure (budget, LLM down, malformed output twice, policy, unknown citations, flagged
input) escalates the case to a human with a reason. Actions are simulated and happen only after
the required number of distinct human approvals. Checkpoints let a case wait across restarts.
"""

import hashlib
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
from triagecrew.agents.schemas import ActionProposal, EvidenceItem, EvidencePack, Verdict
from triagecrew.crew.store import CaseStore
from triagecrew.guardrails.input import PromptGuard, guard_case
from triagecrew.guardrails.output import PolicyViolation, check_citations, required_approvers
from triagecrew.llm.client import Budget, BudgetExceeded, LLMUnavailable, SchemaError

TP = "TruePositive"
# The Phase 1 model is the stronger grader (live eval: crew 0.781 vs model 0.856 macro-F1), so the crew
# never changes the grade: a confident disagreement backed by evidence beyond the model score goes to a
# human; any other disagreement keeps the model's grade. Threshold fixed a priori.
OVERRIDE_CONFIDENCE = 0.9
SAME_AT_ONCE = 150  # shortcut: one request has to name them all (MAX_BODY in api/app.py), the rest wait for the next click


class NotCounted(RuntimeError):
    """A person's decision has no effect (nearly always: it was not recorded); the text tells them why."""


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

    def persons_grade(s: CaseState) -> str | None:
        return next((lb["grade"] for lb in reversed(cases.labels(s["case_id"]))), None)

    @guarded
    def input_guard(s: CaseState) -> dict:
        key = tuple(s["key"])
        pack = EvidencePack(case_key=key, items=store.incident_items(key), model=model_info(key))
        result = guard_case(pack, guard)
        cases.audit(s["case_id"], "input_guard", flagged=result.flagged, score=result.score,
                    item=result.field, reason=result.reason)
        if result.flagged:
            return {"pack": pack.model_dump(), **escalate(s, f"input_guard:{result.reason}", item=result.field)}
        if grade := persons_grade(s):  # so that the agents know why they are looking
            pack.items.append(EvidenceItem(evidence_id="person:grade", source="person", facts={"grade": grade}))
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
        person = persons_grade(s)  # stands, whatever the model or the agents think
        known = person or pack.model.get("pred")
        override = bool(known) and verdict.grade != known
        own_evidence = any(c.split("|", 1)[0].strip() != "model:phase1" for c in verdict.cited_evidence)
        confident = override and not person and verdict.confidence >= OVERRIDE_CONFIDENCE and own_evidence
        final = known if override else verdict.grade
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
        if verdict.grade != TP:
            cases.update(s["case_id"], status="closed_no_action")
            return {"status": "closed_no_action"}
        if proposal is None or proposal.action == "none":  # a recognised attack is never closed without a person
            return escalate(s, "no_action")
        needed = required_approvers(proposal, store, pack)
        cases.update(s["case_id"], status="awaiting_approval", approvers_needed=needed)
        cases.audit(s["case_id"], "awaiting_approval", approvers_needed=needed)
        return {"status": "awaiting_approval", "approvers_needed": needed}

    def approval(s: CaseState) -> dict:
        # Re-runs from the top on every resume. Only the approvals table counts: decide() writes a decision there
        # before it resumes, so an answer the graph kept from a failed resume is never used.
        cid, needed = s["case_id"], s["approvers_needed"]
        while True:
            decisions = cases.approvals(cid)
            if any(d["decision"] == "reject" for d in decisions) and not cases.actions(cid):
                cases.update(cid, status="rejected")
                return {"status": "rejected"}
            approvers = [d["approver"] for d in decisions if d["decision"] == "approve"]
            if len(approvers) >= needed:
                return {"status": "approved", "approved_by": approvers}
            interrupt({"case_id": cid, "proposal": s["proposal"], "approvers_needed": needed,
                       "approved_by": approvers})

    def act(s: CaseState) -> dict:
        p, cid = ActionProposal.model_validate(s["proposal"]), s["case_id"]
        new = cases.add_action(cid, p.action, p.target_col, p.target_value, ",".join(s["approved_by"]))
        done = cases.actions(cid)
        if not done:  # somebody rejected it since the approval: nothing was recorded, and nothing can be any more
            cases.update(cid, status="rejected")
            return {"status": "rejected"}
        cases.update(cid, status="actioned")
        cases.audit(cid, "action_simulated", action=done[0]["action"], approved_by=done[0]["approved_by"].split(","),
                    **({} if new else {"note": "recorded at an earlier try"}))
        cases.attack_found(cid)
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


def approval_lost(graph, cases: CaseStore, case_id: str) -> bool:
    """The case says it awaits approval, but a database error or a dying worker kept the crew's state from being saved
    at the approval step, so a decision could not be acted on. Never true once somebody's decision is recorded."""
    return graph.get_state(_config(case_id)).next != ("approval",) and not cases.approvals(case_id)


def kept_status(graph, cases: CaseStore, case: dict | None) -> str | None:
    """None if the case may be investigated, or closed by the routing: it is new, has no proposal yet, or its approval
    was lost (then it is taken back here). Else the status it keeps; 'deciding' means look again soon."""
    if not case or no_proposal_yet(case):
        return None
    if case["status"] == "awaiting_approval" and approval_lost(graph, cases, case["case_id"]):
        # atomic: a person may have started deciding since `case` was read
        return None if cases.claim(case["case_id"], "awaiting_approval", "investigating") else "deciding"
    return case["status"]


def run_case(graph, cases: CaseStore, key: tuple[str, str]) -> str:
    case_id = f"{key[0]}:{key[1]}"
    existing = cases.get(case_id)
    if kept := kept_status(graph, cases, existing):  # approvals belong to the proposal they were given for
        if kept != "deciding":
            cases.audit(case_id, "rerun_refused", status=kept)
        return kept
    if existing:
        cases.update(case_id, status="investigating", reason=None, verdict_json=None, proposal_json=None)
    else:
        cases.create(case_id, *key)
    cases.audit(case_id, "retried" if existing else "started")
    graph.invoke({"case_id": case_id, "key": list(key), "started": time.time(), "status": "investigating",
                  "reason": "", "verdict": None, "proposal": None, "budget_calls": 0, "budget_tokens": 0},
                 _config(case_id))
    return cases.get(case_id)["status"]


def decide(graph, cases: CaseStore, case_id: str, approver: str, approve: bool, seen: str, **where) -> str:
    """Records one person's decision on the proposal they saw (`seen`, its proposal_id) and lets the crew act on it.
    Returns the case's new status, or raises NotCounted if the decision has no effect; after any other error the same
    person may simply decide again. `where`, for the audit trail: the cases it counts for `also`, or the one it was given `on`, and
    `since` when if this case came in later."""
    approver = approver.strip().casefold()  # "Alice " and "alice" are one person
    if not approver:
        raise ValueError("approver name is required")
    answer = "approve" if approve else "reject"
    cases.release_decisions()
    if not cases.claim(case_id, "awaiting_approval", "deciding"):  # one decision at a time
        status = (cases.get(case_id) or {"status": "unknown"})["status"]
        cases.audit(case_id, "decision_ignored", approver=approver, approve=approve, status=status)
        raise NotCounted(f"Your decision was not recorded: the case is {status}, not awaiting approval.")
    try:
        if approval_lost(graph, cases, case_id):
            cases.audit(case_id, "decision_not_counted", approver=approver, approve=approve,
                        reason="crew state not saved")
            if cases.run_again(case_id):  # else its worker is not done with it and will take it back itself
                cases.update(case_id, proposal_json=None)
                cases.claim(case_id, "deciding", "investigating")
            raise NotCounted("Your decision was not recorded: the investigation of this case was cut off and has to be "
                             "finished or run again. Please read the new proposal when it is ready, and decide then.")
        if seen != proposal_id(cases.get(case_id)):  # nobody can replace the proposal while the case is `deciding`
            cases.audit(case_id, "decision_not_counted", approver=approver, approve=approve,
                        reason="proposal changed", seen=seen)
            raise NotCounted("Your decision was not recorded: the proposal has changed since you opened the case. Open "
                             "the case again, read the new proposal and decide on that.")
        earlier = {d["approver"]: d["decision"] for d in cases.approvals(case_id)}.get(approver, answer)
        if earlier != answer:
            cases.audit(case_id, "decision_ignored", approver=approver, approve=approve,
                        status=f"already chose {earlier}")
            raise NotCounted(f"Your decision was not recorded: you already chose '{earlier}' on this case, and one "
                             "person's first decision stands.")
        cases.audit(case_id, "decision", approver=approver, approve=approve, **where)
        cases.add_approval(case_id, approver, answer, where.get("since"))  # before the crew resumes: it only reads this table
        # the crew ignores the value; the release before this one (447be5d) reads it, should we have to go back to it
        graph.invoke(Command(resume={"approver": approver, "approve": approve}), _config(case_id))
    finally:
        cases.claim(case_id, "deciding", "awaiting_approval")  # still waiting, or something above failed
    status = cases.get(case_id)["status"]
    if status == "actioned" and not approve:
        cases.audit(case_id, "decision_ignored", approver=approver, approve=approve, status="action already run")
        raise NotCounted("Your rejection came too late: the approved action had already run when you decided. The case "
                         "is now actioned.")
    return status


def same_action(cases: CaseStore, case: dict) -> dict[str, str]:
    """The other cases that wait for the very action `case` waits for, on the same thing at the same organisation:
    {case: proposal_id}, the oldest first. Not those that need more people than it does, or that a person graded as harmless."""
    def wanted(c: dict) -> tuple:
        p = json.loads(c["proposal_json"] or "{}")
        return p.get("action"), p.get("target_col"), p.get("target_value")
    graded = cases.own_grades(case["org_id"])
    same = [c for c in cases.waiting(case["org_id"]) if wanted(c) == wanted(case) and c["case_id"] != case["case_id"]
            and c["approvers_needed"] <= case["approvers_needed"] and graded.get(c["case_id"], TP) == TP]
    return {c["case_id"]: proposal_id(c) for c in same[:SAME_AT_ONCE]}


def settle(graph, cases: CaseStore, case_id: str, others: dict[str, str], before: bool = False) -> None:
    """The approved action of `case_id` has run: its approvals count for the `others` too, which wait for the same one
    (same_action()), or came in later (`before`: approved_before() in worker.py). Each goes the usual way, so whatever stops a decision there
    keeps that case waiting."""
    people = [a for a in cases.approvals(case_id) if a["decision"] == "approve"]
    for other, seen in others.items():
        for a in reversed(people):  # the last one first: their page listed it
            if cases.get(other)["status"] != "awaiting_approval":
                break  # settled, or somebody was faster
            try:
                decide(graph, cases, other, a["approver"], True, seen, on=case_id, **({"since": a["ts"]} if before else {}))
            except NotCounted:  # its history says why
                break
        if cases.get(case_id)["status"] == "undone":  # since this one's turn began: so it is undone too, and the rest wait on
            who = [json.loads(e["detail_json"])["approver"] for e in cases.audit_log(case_id) if e["event"] == "undone"]
            _undo_too(cases, other, case_id, who[-1])
            break


def undo(cases: CaseStore, case_id: str, person: str) -> int:
    """Takes an approved action back, on one person's word. What it was about is free again then, so this counts in every
    case in which the action stands. Returns how many others these are, or raises NotCounted."""
    case = cases.get(case_id)
    if case["status"] != "actioned":
        raise NotCounted(f"There is no action to undo: the case is {case['status']}.")
    others = cases.stands_in(case)
    cases.undo(case_id, others, person)
    # an approval that is still settling cases may have reached one just now; those that it reaches from here on, settle() undoes
    return len(others) + sum([_undo_too(cases, other, case_id, person) for other in cases.stands_in(case)])


def _undo_too(cases: CaseStore, other: str, on: str, person: str) -> bool:
    """`other` was settled while the person undid the action on the case `on`, so it is undone there too."""
    if undone := cases.claim(other, "actioned", "undone"):
        cases.audit(other, "undone", approver=person, on=on)
    return undone


def proposal_id(case: dict) -> str:
    """Names the proposal a case shows, so that a decision can say which one the person read. A new investigation that
    proposes exactly the same keeps the id."""
    return hashlib.sha256((case.get("proposal_json") or "").encode()).hexdigest()[:16]


def case_summary(cases: CaseStore, case_id: str) -> dict:
    case = cases.get(case_id) or {}
    return {**case, "proposal_id": proposal_id(case), "verdict": json.loads(case.get("verdict_json") or "null"),
            "proposal": json.loads(case.get("proposal_json") or "null")}
