"""Analyst console. Talks to the API only; the token lives in this browser session's memory, never on disk.

  streamlit run src/triagecrew/console/app.py       # TRIAGECREW_API=http://localhost:8000
"""

import json
import os

import httpx
import streamlit as st

API = os.environ.get("TRIAGECREW_API", "http://localhost:8000")
STATUSES = ["", "awaiting_approval", "escalated", "auto_closed", "closed_no_action", "actioned", "rejected",
            "investigating"]
GRADES = ["TruePositive", "BenignPositive", "FalsePositive"]


def call(method: str, path: str, **kw):
    r = httpx.request(method, API + path, headers={"Authorization": f"Bearer {st.session_state.token}"},
                      timeout=30, **kw)
    if r.status_code in (401, 403):
        st.error("Not allowed: your token is invalid, expired, or its role cannot do this.")
        return None
    if r.status_code >= 400:
        st.error(f"{r.status_code}: {r.json().get('detail', r.text)}")
        return None
    return r.json()


def model_info(audit: list[dict]) -> dict:
    for e in audit:
        if e["event"] in ("routed_to_crew", "auto_closed"):
            return json.loads(e["detail_json"])
    return {}


def case_page():
    status = st.selectbox("Status", STATUSES, format_func=lambda s: s or "all")
    rows = call("GET", "/cases", params={"status": status} if status else {}) or []
    st.dataframe(rows, use_container_width=True, hide_index=True)
    ids = [r["case_id"] for r in rows]
    if not ids:
        return
    case_id = st.selectbox("Open case", ids)
    case = call("GET", f"/cases/{case_id}")
    if not case:
        return
    st.subheader(f"Case {case_id}: {case['status']}" + (f" ({case['reason']})" if case.get("reason") else ""))
    info = model_info(case["audit"])
    if info:
        st.markdown(f"**Model:** {info.get('pred')} · p(TP) {float(info.get('p_TP', 0)):.3f} · route {info.get('route')}")
        if info.get("top_features"):
            st.caption("Top reasons (SHAP): " + str(info["top_features"]))
    v = case.get("verdict") or {}
    if v.get("summary"):
        st.markdown(f"**Crew verdict:** {v.get('grade')} (confidence {v.get('confidence')})  \n{v['summary']}")
        st.caption("Evidence cited: " + ", ".join(v.get("cited_evidence", [])))
    p = case.get("proposal")
    if p:
        st.markdown(f"**Proposed action:** `{p['action']}` on {p['target_col']} = `{p['target_value']}`  \n{p['reason']}")
    if case["status"] == "awaiting_approval":
        need, have = case.get("approvers_needed") or 1, len(case["approvals"])
        st.info(f"Needs {need} approver(s); {have} so far. You approve as the person on your token.")
        a, r = st.columns(2)
        for col, label, ok in ((a, "Approve", True), (r, "Reject", False)):
            if col.button(label, key=f"{label}-{case_id}") and (res := call("POST", f"/cases/{case_id}/decision",
                                                                             json={"approve": ok})):
                st.success(f"Case is now {res['status']}")
    with st.expander("Audit trail"):
        st.dataframe(case["audit"], use_container_width=True, hide_index=True)


def spot_page():
    st.caption("A 2% random sample of auto-closed cases. Your grade is stored as a label for retraining.")
    for c in call("GET", "/spot-checks") or []:
        cols = st.columns([2, 2, 1])
        cols[0].write(c["case_id"])
        grade = cols[1].selectbox("Your grade", GRADES, key=f"g-{c['case_id']}", label_visibility="collapsed")
        if cols[2].button("Save", key=f"s-{c['case_id']}") and call("POST", f"/spot-checks/{c['case_id']}",
                                                                      json={"grade": grade}):
            st.success(f"Saved {c['case_id']}")


st.set_page_config(page_title="triagecrew", layout="wide")
st.title("triagecrew console")
st.session_state.setdefault("token", "")
st.session_state.token = st.sidebar.text_input("Access token", value=st.session_state.token, type="password").strip()
page = st.sidebar.radio("Page", ["Cases", "Spot-checks"])
if not st.session_state.token:
    st.info("Paste your access token in the sidebar to start.")
else:
    case_page() if page == "Cases" else spot_page()
