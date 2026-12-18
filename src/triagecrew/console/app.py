"""Analyst console (Gradio). Talks to the API only; the token lives in the browser session, never on disk.

Who you are: a pasted token, else your Hugging Face sign-in (the Space owner is admin, TRIAGECREW_ROLES names
others, everyone else is an analyst), else with PUBLIC_DEMO a read-only guest.

Served by `python -m triagecrew.serve` (API at /api, console at /).
"""

import json
import os
import re

import gradio as gr
import httpx

from triagecrew.api.auth import issue_token
from triagecrew.drift import MAX_N, MIN_N
from triagecrew.ingest import LABEL_COLS, MAX_ROWS, REQUIRED, STRING_COLS, TEMPLATE

STATUSES = ["awaiting_approval", "escalated", "auto_closed", "closed_no_action", "actioned", "rejected",
            "investigating", "deciding", "all"]
GRADES = ["TruePositive", "BenignPositive", "FalsePositive"]
COLUMNS = ["case_id", "status", "reason", "approvers_needed"]
CASE_ID = re.compile(r"^\d{1,15}:\d{1,15}$")


class ApiError(Exception):
    pass


def api_base() -> str:
    return os.environ.get("TRIAGECREW_API") or f"http://127.0.0.1:{os.environ.get('PORT', '7860')}/api"


def role_for(username: str) -> str:
    name = username.strip().casefold()
    if name == os.environ.get("SPACE_AUTHOR_NAME", "").casefold():  # set by Hugging Face: the Space's owner
        return "admin"
    pairs = (p.split(":", 1) for p in os.environ.get("TRIAGECREW_ROLES", "").split(",") if ":" in p)
    roles = {u.strip().casefold(): r.strip() for u, r in pairs}
    return roles.get(name, os.environ.get("TRIAGECREW_DEFAULT_ROLE", "analyst"))


def session_token(token: str | None, profile) -> str:
    """The token this browser acts with; minted here because the console and the API share one key."""
    token = token or ""  # None until the closed "Access token" accordion is first opened
    if token.strip():
        return token.strip()
    key = os.environ.get("TRIAGECREW_JWT_KEY")
    if profile is not None and key:
        return issue_token(profile.username, role_for(profile.username), 60, key)
    if os.environ.get("PUBLIC_DEMO") == "1" and key:
        return issue_token("public:guest", "viewer", 60, key)  # ":" is never in a Hugging Face user name
    return ""


def call(token: str, method: str, path: str, content_type: str | None = None, **kw):
    if not token.strip():
        raise ApiError("Sign in with Hugging Face (top) or paste an access token first.")
    headers = {"Authorization": f"Bearer {token.strip()}"} | ({"Content-Type": content_type} if content_type else {})
    r = httpx.request(method, api_base() + path, headers=headers, timeout=60, **kw)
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
             *([f"**Model:** {w['model']}" + (f" ({w['model_error']})" if w.get("model_error") else "")]
               if w.get("model") else []),
             *([f"**Shadow:** {w['shadow'] or 'off'}" + (f" ({w['shadow_error']})" if w.get("shadow_error") else "")]
               if w.get("shadow") or w.get("shadow_error") else []),
             "**Jobs:** " + (", ".join(f"{k} {v}" for k, v in sorted(st["jobs"].items())) or "none"),
             "**Cases:** " + (", ".join(f"{k} {v}" for k, v in sorted(st["cases"].items())) or "none")]
    return " · ".join(parts)


def list_cases(token: str, status: str):
    try:
        rows = call(token, "GET", "/cases", params={} if status == "all" else {"status": status})
    except ApiError as e:
        return [], str(e)
    return [[r[c] for c in COLUMNS] for r in rows], f"{len(rows)} case(s)"


def example_case(token: str) -> str:
    """A case worth showing first: one that went all the way to an action, else one waiting for a decision."""
    for status in ("actioned", "awaiting_approval"):
        rows, _ = list_cases(token, status)
        if rows:
            return rows[0][0]
    return ""


def model_info(audit: list[dict]) -> dict:
    for e in audit:
        if e["event"] in ("routed_to_crew", "auto_closed"):
            return json.loads(e["detail_json"])
    return {}


def case_detail(token: str, case_id: str) -> tuple[str, dict]:
    """The case, and which proposal it showed (Approve and Reject send exactly that)."""
    try:
        case = call(token, "GET", f"/cases/{checked(case_id)}")
    except ApiError as e:
        return str(e), {}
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
        lines.append(f"Needs {case.get('approvers_needed') or 1} approver(s); "
                     f"{sum(a['decision'] == 'approve' for a in case['approvals'])} so far. "
                     "You approve as the person on your token.")
    if case.get("labels"):
        lb = case["labels"][-1]
        lines.append(f"**Label:** {lb['grade']} by {lb['analyst']} ({lb['source']})")
    lines.append("**Audit trail:** " + " → ".join(e["event"] for e in case["audit"]))
    return "\n\n".join(lines), {k: case[k] for k in ("case_id", "proposal_id")}


def decide(token: str, case_id: str, approve: bool, seen: dict | None) -> str:
    if not seen or seen["case_id"] != case_id.strip():
        return "Open the case first: the case in the box is not the one on screen."
    try:
        res = call(token, "POST", f"/cases/{seen['case_id']}/decision",
                   json={"approve": approve, "proposal_id": seen["proposal_id"]})
    except ApiError as e:
        return str(e)
    except httpx.HTTPError:  # the API can take longer than our timeout while the database is away
        return ("No answer, so your decision may or may not have been recorded. Open the case and decide again: that is "
                "safe, nobody is counted twice.")
    return f"Case {seen['case_id']} is now **{res['status']}**."


def correct_grade(token: str, case_id: str, grade: str) -> str:
    try:
        call(token, "POST", f"/cases/{checked(case_id)}/grade", json={"grade": grade})
    except ApiError as e:
        return str(e)
    return f"Saved {grade} for {case_id.strip()} as a label."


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


def model_health(token: str, hours: int = 24):
    """Markdown summary and the feature PSI table (worst first)."""
    try:
        h = call(token, "GET", "/model/health", params={"hours": int(hours or 24)})
    except ApiError as e:
        return str(e), []
    if not h.get("available", True):
        return h["detail"], []
    mix = ", ".join(f"{k} {v:.0%}" for k, v in h["pred_mix"].items()) or "none"
    ref = ", ".join(f"{k} {v:.0%}" for k, v in h["ref_pred_mix"].items())
    pred_psi = "n/a" if h["pred_psi"] is None else f"{h['pred_psi']:.3f}"
    lines = [f"### Drift: {h['level']} (production model {h['model_version']})",
             f"{h['n']} incident(s) scored in the last {h['hours']} h"
             + (f" (the latest {MAX_N:,} only)" if h.get("capped") else "") + ". PSI under 0.1 is stable, 0.1-0.25 worth "
             "watching, over 0.25 drift" + (f"; fewer than {MIN_N} incidents give no verdict." if h["level"] == "too_few"
                                            else "."),
             f"**Predicted mix:** {mix} (training: {ref}) · PSI {pred_psi}",
             "**Daily mix:** " + (" · ".join(f"{d['day']}: {d['n']} ("
                                             + ", ".join(f"{k} {v:.0%}" for k, v in d["pred_mix"].items()) + ")"
                                             for d in h["daily"]) or "none")]
    if r := h.get("retrain"):
        lines.append(f"**Retrain recommended:** {'; '.join(r['reasons'])} (see docs/runbooks/model-promotion.md)."
                     if r["recommended"] else
                     f"**Retrain:** not needed yet ({r['new_labels']} of {r['min_labels']} new labels, no drift).")
    try:
        lines.append(shadow_summary(call(token, "GET", "/model/shadow")))
    except ApiError as e:
        lines.append(f"**Shadow:** {e}")
    return "\n\n".join(lines), [[f["feature"], f["psi"], f["level"]] for f in h["features"]]


def shadow_summary(s: dict) -> str:
    if not s.get("available", True):
        return f"**Shadow:** {s['detail']}."
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"  # noqa: E731
    rc, lb, gate = s["route_changes"], s["labelled"], s["gate"]
    return (f"### Shadow: candidate {s['candidate']} vs production {s['production']}\n\n"
            f"{s['n']} incident(s) scored by both; they agree on {pct(s['agreement'])} of grades. "
            f"Routes that would change: to the crew {rc['to_crew']}, to the fast path {rc['to_fast_path']}"
            + (f" (e.g. {', '.join(rc['cases'][:5])})" if rc["cases"] else "") + ". "
            f"Accuracy on people's labels: {s['production']} {pct(lb['production_accuracy'])}, "
            f"{s['candidate']} {pct(lb['candidate_accuracy'])} ({lb['n']} labelled). "
            f"Promotion gate: {gate['incidents']} shadowed, {gate['min_incidents']} needed: "
            + ("met" if gate["met"] else "not yet") + ".")


def promotion_view(token: str) -> tuple[str, dict]:
    """The checklist, and what was on screen (the buttons send exactly these versions)."""
    try:
        p = call(token, "GET", "/model/promotion")
    except ApiError as e:
        return f"**Promotion:** {e}", {}
    lines = [f"### Promotion (production: {p['production']})"]
    if p["candidate"]:
        lines.append(f"Candidate {p['candidate']}: " + ("ready to promote" if p["ready"] else "not ready to promote")
                     + "\n\n" + "\n".join(f"- {'pass' if c['ok'] else 'FAIL'}: {c['check']} ({c['detail']})"
                                           for c in p["checks"]))
    else:
        lines.append("No candidate model.")
    lines.append(f"A rollback restores {p['rollback_to']}." if p["rollback_to"] else "Nothing to roll back to.")
    return "\n\n".join(lines), p


def promote(token: str, seen: dict | None) -> str:
    if not (seen or {}).get("candidate"):
        return "Refresh first: no candidate is on screen."
    try:
        r = call(token, "POST", "/model/promote", json={"version": seen["candidate"]})
    except ApiError as e:
        return f"Not promoted: {e}"
    return f"Promoted {r['production']} (was {r['previous']}). The worker switches within 30 s (see the status line)."


def roll_back(token: str, seen: dict | None) -> str:
    if not (seen or {}).get("rollback_to"):
        return "Refresh first: nothing to roll back to is on screen."
    try:
        r = call(token, "POST", "/model/rollback", json={"to": seen["rollback_to"]})
    except ApiError as e:
        return f"Not rolled back: {e}"
    return (f"Rolled back to {r['production']}; {r['previous']} is marked rolled back. The worker switches within "
            "30 s (see the status line).")


def upload_alerts(token: str, data: bytes | None) -> str:
    if not data:
        return "Please choose a CSV file first."
    try:
        res = call(token, "POST", "/alerts", content_type="text/csv", content=data)
    except ApiError as e:
        return str(e)
    return (f"Queued {res['rows']} alert row(s) in {len(res['incidents'])} incident(s) for your organisation "
            f"{res['org_id']}. They appear under Cases as the worker gets to them.")


def is_guest(token: str | None, profile) -> bool:
    return profile is None and not (token or "").strip()


def whoami(profile) -> str:
    if profile is not None:
        return f"Signed in as **{profile.username}** ({role_for(profile.username)})."
    if os.environ.get("PUBLIC_DEMO") == "1":
        return "Not signed in: read-only demo. Sign in to grade, decide or upload."
    return "Not signed in."


def _row_id(evt: gr.SelectData) -> str:
    return str(evt.row_value[0])


def build() -> gr.Blocks:
    # Gradio fills `profile` with the signed-in Hugging Face user (None when not signed in)
    def h_list(t, st, profile: gr.OAuthProfile | None):
        return list_cases(session_token(t, profile), st)

    def h_status(t, profile: gr.OAuthProfile | None):
        return system_status(session_token(t, profile))

    def h_detail(t, c, profile: gr.OAuthProfile | None):
        return case_detail(session_token(t, profile), c)

    def h_approve(t, c, seen, profile: gr.OAuthProfile | None):
        return decide(session_token(t, profile), c, True, seen)

    def h_reject(t, c, seen, profile: gr.OAuthProfile | None):
        return decide(session_token(t, profile), c, False, seen)

    def h_correct(t, c, g, profile: gr.OAuthProfile | None):
        return correct_grade(session_token(t, profile), c, g)

    def h_spots(t, profile: gr.OAuthProfile | None):
        return spot_list(session_token(t, profile))

    def h_spot_save(t, c, g, profile: gr.OAuthProfile | None):
        return spot_save(session_token(t, profile), c, g)

    def h_health(t, hours, profile: gr.OAuthProfile | None):
        return model_health(session_token(t, profile), hours)

    def h_promotion(t, profile: gr.OAuthProfile | None):
        return promotion_view(session_token(t, profile))

    def h_promote(t, seen, profile: gr.OAuthProfile | None):
        return promote(session_token(t, profile), seen)

    def h_roll_back(t, seen, profile: gr.OAuthProfile | None):
        return roll_back(session_token(t, profile), seen)

    def h_upload(t, data, profile: gr.OAuthProfile | None):
        return upload_alerts(session_token(t, profile), data)

    def h_who(profile: gr.OAuthProfile | None):
        return whoami(profile)

    def h_example(t, profile: gr.OAuthProfile | None):
        tok = session_token(t, profile)
        example = example_case(tok) if tok and is_guest(t, profile) else ""
        return (example, *case_detail(tok, example)) if example else ("", "", {})

    def h_controls(t, profile: gr.OAuthProfile | None):  # only tidies the page: the API checks every role itself
        return [gr.update(visible=not is_guest(t, profile))] * 4

    with gr.Blocks(title="triagecrew") as ui:
        gr.Markdown("# triagecrew console\nSecurity alert triage: a model routes each incident, an agent crew "
                    "investigates the risky ones, and people approve any action.")
        with gr.Row():
            if os.environ.get("SYSTEM") == "spaces":  # elsewhere Gradio fakes the sign-in and needs an HF login
                gr.LoginButton()
            who = gr.Markdown()
        with gr.Accordion("Access token (only if you were given one)", open=False):
            token = gr.Textbox(label="Access token", type="password", placeholder="paste the token you were given")
        with gr.Tab("Cases"):
            with gr.Row():
                status = gr.Dropdown(STATUSES, value="all", label="Status")
                refresh = gr.Button("Refresh")
            with gr.Row():  # the list and the open case side by side; they stack on a phone
                with gr.Column():
                    table = gr.Dataframe(headers=COLUMNS, interactive=False, max_height=420)
                    listed = gr.Markdown()
                    system = gr.Markdown()
                with gr.Column():
                    case_id = gr.Textbox(label="Case (click a row, or type org:incident)")
                    open_case = gr.Button("Open case")
                    detail, case_seen = gr.Markdown(), gr.State({})
                    with gr.Column(visible=False) as decide_controls:
                        with gr.Row():
                            approve = gr.Button("Approve", variant="primary")
                            reject = gr.Button("Reject", variant="stop")
                        outcome = gr.Markdown()
                        with gr.Row():
                            fix_grade = gr.Dropdown(GRADES, value="TruePositive", label="Correct grade (stored as a label)")
                            fix = gr.Button("Save label")
                        fixed = gr.Markdown()
            refresh.click(h_list, [token, status], [table, listed])
            refresh.click(h_status, [token], system)
            table.select(_row_id, None, case_id).then(h_detail, [token, case_id], [detail, case_seen])
            open_case.click(h_detail, [token, case_id], [detail, case_seen])
            approve.click(h_approve, [token, case_id, case_seen], outcome)
            reject.click(h_reject, [token, case_id, case_seen], outcome)
            fix.click(h_correct, [token, case_id, fix_grade], fixed)
        with gr.Tab("Spot-checks", visible=False) as spot_tab:
            gr.Markdown("A 2% random sample of auto-closed cases. Your grade is stored as a label for retraining.")
            spot_refresh = gr.Button("Refresh")
            spots = gr.Dataframe(headers=["case_id"], interactive=False)
            spot_msg = gr.Markdown()
            spot_id = gr.Textbox(label="Case")
            grade = gr.Dropdown(GRADES, value="FalsePositive", label="Your grade")
            save = gr.Button("Save grade")
            saved = gr.Markdown()
            spot_refresh.click(h_spots, [token], [spots, spot_msg])
            spots.select(_row_id, None, spot_id)
            save.click(h_spot_save, [token, spot_id, grade], saved)
        with gr.Tab("Model health"):
            gr.Markdown("Do recent incidents look like the ones the model learned from? PSI compares each "
                        "router feature and the predicted-grade mix with the training sample.")
            with gr.Row():
                hours = gr.Number(24, label="Last hours", precision=0, minimum=1, maximum=720)
                health_refresh = gr.Button("Refresh")
            health = gr.Markdown()
            psi_table = gr.Dataframe(headers=["feature", "psi", "level"], interactive=False)
            health_refresh.click(h_health, [token, hours], [health, psi_table])
            promo, promo_seen = gr.Markdown(), gr.State({})
            with gr.Column(visible=False) as promote_controls:
                with gr.Row():
                    promote_btn, roll_back_btn = gr.Button("Promote candidate (admin)"), gr.Button("Roll back (admin)")
                promo_out = gr.Markdown()
            health_refresh.click(h_promotion, [token], [promo, promo_seen])
            for btn, fn in ((promote_btn, h_promote), (roll_back_btn, h_roll_back)):  # then show the new state
                btn.click(fn, [token, promo_seen], promo_out).then(h_promotion, [token], [promo, promo_seen])
        with gr.Tab("Upload alerts"):
            gr.Markdown(
                f"Upload a CSV of your own alerts (up to {MAX_ROWS:,} rows, 2 MB) in GUIDE's columns. Required: "
                f"{', '.join(REQUIRED)}; the other GUIDE columns are optional. Names, addresses and other text are "
                "replaced by pseudonymous numbers before anything is stored. These columns are kept as typed, so put no "
                f"personal data in them: {', '.join(sorted(STRING_COLS - set(LABEL_COLS)))}. Your cases are visible only to you "
                "and the admins. Note: the model was trained on GUIDE's organisations and is clearly weaker "
                "on new ones, so do not rely on the grades of an upload.")
            gr.Code(TEMPLATE, label="Example file (copy into a .csv)")
            with gr.Column(visible=False) as upload_controls:
                file = gr.File(label="Your CSV", file_types=[".csv"], type="binary")
                send = gr.Button("Upload", variant="primary")
                sent = gr.Markdown()
            send.click(h_upload, [token, file], sent)
        controls = [decide_controls, spot_tab, promote_controls, upload_controls]
        ui.load(h_who, None, who)
        ui.load(h_controls, [token], controls)
        token.change(h_controls, [token], controls)
        ui.load(h_list, [token, status], [table, listed])
        ui.load(h_status, [token], system)
        ui.load(h_example, [token], [case_id, detail, case_seen])
    return ui
