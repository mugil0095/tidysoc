"""Analyst console (Gradio). Talks to the API only; the token lives in the browser session, never on disk.

Served by `python -m triagecrew.serve` (API at /api, console at /).
"""

import json
import os
import re

import gradio as gr
import httpx

STATUSES = ["awaiting_approval", "escalated", "auto_closed", "closed_no_action", "actioned", "rejected",
            "investigating", "all"]
GRADES = ["TruePositive", "BenignPositive", "FalsePositive"]
COLUMNS = ["case_id", "status", "reason", "approvers_needed"]
CASE_ID = re.compile(r"^\d{1,12}:\d{1,12}$")


class ApiError(Exception):
    pass


def api_base() -> str:
    return os.environ.get("TRIAGECREW_API") or f"http://127.0.0.1:{os.environ.get('PORT', '7860')}/api"


def call(token: str, method: str, path: str, **kw):
    if not token.strip():
        raise ApiError("Paste your access token first.")
    r = httpx.request(method, api_base() + path, headers={"Authorization": f"Bearer {token.strip()}"}, timeout=30, **kw)
    if r.status_code in (401, 403):
        raise ApiError("Not allowed: the token is invalid, expired, or its role cannot do this.")
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ApiError(f"{r.status_code}: {detail}")
    return r.json()


def checked(case_id: str) -> str:
    case_id = case_id.strip()
    if not CASE_ID.match(case_id):
        raise ApiError("Case id must look like org:incident, e.g. 7:123.")
    return case_id


def system_status(token: str) -> str:
    try:
        st = call(token, "GET", "/status")
    except ApiError as e:
        return str(e)
    w = st.get("worker") or {"stage": "not run here", "error": None}
    parts = [f"**Worker:** {w['stage']}" + (f" ({w['error']})" if w.get("error") else ""),
             "**Jobs:** " + (", ".join(f"{k} {v}" for k, v in sorted(st["jobs"].items())) or "none"),
             "**Cases:** " + (", ".join(f"{k} {v}" for k, v in sorted(st["cases"].items())) or "none")]
    return " · ".join(parts)


def list_cases(token: str, status: str):
    try:
        rows = call(token, "GET", "/cases", params={} if status == "all" else {"status": status})
    except ApiError as e:
        return [], str(e)
    return [[r[c] for c in COLUMNS] for r in rows], f"{len(rows)} case(s)"


def model_info(audit: list[dict]) -> dict:
    for e in audit:
        if e["event"] in ("routed_to_crew", "auto_closed"):
            return json.loads(e["detail_json"])
    return {}


def case_detail(token: str, case_id: str) -> str:
    try:
        case = call(token, "GET", f"/cases/{checked(case_id)}")
    except ApiError as e:
        return str(e)
    lines = [f"### Case {case['case_id']}: {case['status']}" + (f" ({case['reason']})" if case.get("reason") else "")]
    info = model_info(case["audit"])
    if info:
        lines.append(f"**Model:** {info.get('pred')} · p(TP) {float(info.get('p_TP', 0)):.3f} · route {info.get('route')}")
        if info.get("top_features"):
            lines.append(f"Top reasons (SHAP): {info['top_features']}")
    v = case.get("verdict") or {}
    if v.get("summary"):
        lines += [f"**Crew verdict:** {v.get('grade')} (confidence {v.get('confidence')})", v["summary"],
                  "Evidence cited: " + ", ".join(v.get("cited_evidence", []))]
    p = case.get("proposal")
    if p:
        lines += [f"**Proposed action:** `{p['action']}` on {p['target_col']} = `{p['target_value']}`", p["reason"]]
    if case["status"] == "awaiting_approval":
        lines.append(f"Needs {case.get('approvers_needed') or 1} approver(s); {len(case['approvals'])} so far. "
                     "You approve as the person on your token.")
    lines.append("**Audit trail:** " + " → ".join(e["event"] for e in case["audit"]))
    return "\n\n".join(lines)


def decide(token: str, case_id: str, approve: bool) -> str:
    try:
        res = call(token, "POST", f"/cases/{checked(case_id)}/decision", json={"approve": approve})
    except ApiError as e:
        return str(e)
    return f"Case {case_id.strip()} is now **{res['status']}**."


def spot_list(token: str):
    try:
        rows = call(token, "GET", "/spot-checks")
    except ApiError as e:
        return [], str(e)
    return [[r["case_id"]] for r in rows], f"{len(rows)} open spot-check(s)"


def spot_save(token: str, case_id: str, grade: str) -> str:
    try:
        call(token, "POST", f"/spot-checks/{checked(case_id)}", json={"grade": grade})
    except ApiError as e:
        return str(e)
    return f"Saved {grade} for {case_id.strip()}."


def _row_id(evt: gr.SelectData) -> str:
    return str(evt.row_value[0])


def build() -> gr.Blocks:
    with gr.Blocks(title="triagecrew") as ui:
        gr.Markdown("# triagecrew console\nSecurity alert triage: a model routes each incident, an agent crew "
                    "investigates the risky ones, and people approve any action.")
        token = gr.Textbox(label="Access token", type="password", placeholder="paste the token you were given")
        with gr.Tab("Cases"):
            with gr.Row():
                status = gr.Dropdown(STATUSES, value="awaiting_approval", label="Status")
                refresh = gr.Button("Refresh")
            table = gr.Dataframe(headers=COLUMNS, interactive=False)
            listed = gr.Markdown()
            system = gr.Markdown()
            case_id = gr.Textbox(label="Case (click a row, or type org:incident)")
            open_case = gr.Button("Open case")
            detail = gr.Markdown()
            with gr.Row():
                approve = gr.Button("Approve", variant="primary")
                reject = gr.Button("Reject", variant="stop")
            outcome = gr.Markdown()
            refresh.click(list_cases, [token, status], [table, listed])
            refresh.click(system_status, [token], system)
            table.select(_row_id, None, case_id)
            open_case.click(case_detail, [token, case_id], detail)
            approve.click(lambda t, c: decide(t, c, True), [token, case_id], outcome)
            reject.click(lambda t, c: decide(t, c, False), [token, case_id], outcome)
        with gr.Tab("Spot-checks"):
            gr.Markdown("A 2% random sample of auto-closed cases. Your grade is stored as a label for retraining.")
            spot_refresh = gr.Button("Refresh")
            spots = gr.Dataframe(headers=["case_id"], interactive=False)
            spot_msg = gr.Markdown()
            spot_id = gr.Textbox(label="Case")
            grade = gr.Dropdown(GRADES, value="FalsePositive", label="Your grade")
            save = gr.Button("Save grade")
            saved = gr.Markdown()
            spot_refresh.click(spot_list, [token], [spots, spot_msg])
            spots.select(_row_id, None, spot_id)
            save.click(spot_save, [token, spot_id, grade], saved)
    return ui
