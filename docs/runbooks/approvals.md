# Runbook: approvals

**Who can decide:** tokens with role `approver` or `admin`. The approver is the person named in the token, not a
name typed into a form. Cases that touch 5 or more devices or accounts need two different people.

**Stuck case (`awaiting_approval` for long):** open it in the console, read the verdict, the cited evidence and
the proposed action, then approve or reject. Rejecting ends the case with no action.

**A decision was ignored:** the case was not waiting (already decided, rejected, or another decision was being
recorded at that moment). The audit trail shows `decision_ignored` with the status at that time.

**Wrong approval:** actions are simulated in this project; record a note in the audit trail and reject future
cases from the same pattern. In a real deployment, undo the action in the security tool first.

**Issuing tokens:** `python -m triagecrew.api.token_cli --sub <person> --role <role>` on the server, with
`TRIAGECREW_JWT_KEY` set. Tokens expire (default 8 hours). Rotating the key logs everyone out.
