# Runbook: approvals

**Who can decide:** people with role `approver` or `admin`, and on a case from uploaded alerts the person who uploaded
them. The approver is the person named in the token, not a name typed into a form. Two different people are needed when the
action would affect many others: an account used on 5 or more devices, a device used by 5 or more accounts, or an address or
file seen on 5 or more of either. Nobody but the uploader and admins sees an uploaded case, so there the second is an admin.

**Stuck case (`awaiting_approval` for long):** open it in the web app, read the verdict, the cited evidence and
the proposed action, then approve or reject. Rejecting ends the case with no action. A decision counts only for the
proposal that was on screen: API clients send the case's `proposal_id` with it, the command line takes `--proposal`.

**Several cases that wait for the same action** on the same target at the same organisation share a line on the first page. One
approval settles them all. The case page lists them above the buttons, and the approval reaches only the cases on that list, up to
150 at once. Not on it: a case that needs more people, and one that a person has graded as harmless. A case that came in after the
page was opened, or whose proposal has changed since, waits on.
Where two people have to approve, nothing is settled before the second has, and the list on the second one's page counts. The
others follow after the click, about a second each; if the app stops meanwhile, the rest stay in the list. In the audit trail,
`decision` names the cases that an approval counted for (`also`), and in those cases the one it was given on (`on`). A rejection
counts only for its own case, and so does an approval on the command line; API clients send back the `same_action` they were shown.

**New cases that ask for an action somebody has approved already:** for 7 days after an approval they are settled without a
person if all of this holds. Otherwise they wait as usual.
- The model gives the new case a chance of at least 99% that it is an attack, or a person has graded it as one. In an uploader's
  organisation, which the model does not know, only the grade counts.
- The action stands in an earlier case. As many people as the new case needs approved it there, after the last new alerts of that
  case. Every device and account of the new case was in that one too, so an attack that spreads still goes to a person.
- Nobody has graded a case in which the action stands as harmless.

A case settled like this does not make the 7 days longer. In its audit trail, `decision` names the case the approval was given on
(`on`) and when that was (`since`). An undo ends the approval, and the next case asks a person again. So undo the action here too
when you give a cleaned device or account back.

**Cases handed to a person (`escalated`):** open the case, read why, and grade it: that closes it (`closed_by_person`).
Analysts, approvers and admins can do that, and whoever uploaded the alerts for their own cases. Six reasons are special:
- `no_action`: it looks like a real attack, but none of the agents' actions fits it, for example because hundreds of addresses
  are involved and there is no single target. Deal with it in your own tools before you close it.
- `linked_attack`: it had closed without a person, but shares an alert with an attack that people know of. Open that one first
  (`attack` in the audit trail). Graded as a real attack, the case goes back to the agents, who look for an action.
- `similar_attack`: it looks harmless to the model, but the most similar earlier incident was a real attack (`attack` in the
  audit trail; `shared` counts the identifiers of accounts, devices, addresses and files that both have). In our tests about
  half of these were attacks, fewer where people had graded little. Read what the agents found, if they looked at it, and grade
  it: a real attack goes back to them for an action.
- `model_unsure`: it looks harmless to the model, but not clearly: the chance of a real attack is 30% or more. In our tests about
  a third of these were attacks. Deal with it like `similar_attack`.
- `disagrees_with_model`: the agents are confident that the model is wrong. Graded as a real attack, it goes back to them too.
- `llm_unavailable`: the agents try again by themselves (see `llm-quota.md`). A grade is kept, but does not close the case.

**A closed case was a real attack after all:** grade it as one, on its page or under Spot-checks. The agents investigate it
again (`reopened` in the audit trail). They cannot change a person's grade, only propose an action that fits it, which then needs
the usual approval. Closed cases of the same organisation that share an alert with it (`linked_attack`), or for which it is the
most similar earlier incident and at most about a day old (`similar_attack`), are handed to a person, unless a person has graded them.

**A case that came with its grade (`closed_by_person`, reason `graded_in_file`):** the agents left it alone, so it has no
verdict and no action. Grade it as a real attack on its page if they should look for one after all.

**"Your decision was not recorded" or "came too late":** it has no effect, whatever the case does next. The message says why:
- The case was not waiting (already decided, rejected, or another decision was being recorded at that moment). The
  audit trail shows `decision_ignored` with the status at that time.
- The investigation was cut off by a database error, so the proposal on show could not be acted on. The audit trail
  shows `decision_not_counted` with the person and their answer. The case is investigated again; decide on the new
  proposal. To stop a case for good, reject the new proposal too: the first rejection did not count.
- The proposal changed after the person opened the case (`decision_not_counted`, reason `proposal changed`), for example
  because an upload added alerts to the incident. Open the case again and decide on the new one.
- A rejection came after the approved action had run, while a database error kept the case waiting (`decision_ignored`,
  status `action already run`). The case becomes `actioned`; see "Wrong approval".
- The person had already decided the other way on this case: one person's first decision stands (`decision_ignored`).

**Case stuck in `deciding`:** the database or the app failed in the middle of a decision. After 5 minutes the
worker puts it back to `awaiting_approval` (a restart does not make that faster), or, if no worker runs, the next decision
on any case does. Then decide again. A decision that had been recorded still counts, and nobody counts twice.

**"The database did not answer" (503) or "No answer" on approve or reject:** open the case and decide again. If the first
try was recorded, it counts once.

**New alerts for a case (`new_alerts` in the audit trail):**
- Already decided, also by the approval of another case, or graded by a person (`decided: true`): that stands, and the agents do not
  check it again. The upload page names the case to the uploader, who has the new alerts in their file.
- Still waiting for a person: the agents look again and may propose something else. If the model no longer sees an attack, the
  case keeps its proposal and waits on, so that harmless alerts cannot close it.

**Wrong approval:** open the case and choose "Undo it". Whoever may decide on the case can do that, alone, even where two people
had to approve. It counts in every case in which the same action stands on the same target; the page lists them. Cases that still
wait for that action wait on. If the approval is still settling other cases, that stops. In the audit trail, `undone` names the
person and the other cases (`also`; in those, `on` names the case it was done on). An undone case cannot be approved again: the
next one with that device, account or address asks anew. It no longer counts as an attack that people found, so grade it as one if
it was. There is no undo on the command line; API clients call `POST /cases/{case_id}/undo`. Actions are simulated in this project.
In a real deployment, undo the action in the security tool first.

**Issuing tokens:** `python -m triagecrew.api.token_cli --sub <person> --role <role>` on the server, with
`TRIAGECREW_JWT_KEY` set. Tokens expire (default 8 hours). Rotating the key logs everyone out.
