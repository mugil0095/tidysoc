# Security: threats, defences and open gaps

TidySOC reads text that attackers can influence and proposes actions on accounts and devices, so it is built as if any alert
could be hostile. Actions are simulated: it has no access to any real system.

## What is protected
1. No action without the approval of the right number of people.
2. No way for an alert to steer the agents.
3. People's uploaded alerts, and the secrets the app runs with.

## Threats and defences
| Threat | Defence | Checked by |
|---|---|---|
| **Prompt injection:** an alert contains instructions for the agents | Hidden characters are stripped and evidence is passed as marked data. A classifier scores every text an attacker could write; a hit, or a classifier that is down, sends the case to a person. | `tests/test_input_guard.py`, `tests/test_redteam_offline.py`, 30 attacks on the live agents in [results.md](results.md#agent-crew-and-guardrails) |
| **The agents invent evidence or pick a wrong target** | Cited evidence must exist in the case. The target must appear in it and fit the action. Otherwise a person takes over. | `tests/test_output_guard.py` |
| **Hiding an attack under noisy alerts** so that the model closes the incident | The alerts of each detector are also scored alone. One that looks risky sends the whole incident to the agents. Alerts that come in later cannot close a case that waits for a person. | `tests/test_score.py`, `tests/test_worker.py`, stress tests in [results.md](results.md#next-model-and-drift) |
| **The agents act on their own** | Their tools only read. Actions run in a separate step that counts approvals in the database. | `tests/test_crew_graph.py` |
| **One person approves something far-reaching** | Two different people are needed when five or more devices or accounts would be affected; for uploaded alerts, the uploader and an admin. An approval never settles another case that needs more people. Names come from the login, not from a form. | `tests/test_output_guard.py`, `tests/test_crew_graph.py`, `tests/test_settle.py`, `tests/test_tools.py`, `tests/test_api.py` |
| **Approving something other than what was on screen** | Each decision carries the id of the proposal shown; a changed proposal is refused. An approval reaches other cases only if the page listed them and the server finds that they still wait for the same action. New ones with the same action are settled by it for 7 days, but only if every device and account in them was in a case that was approved, and the model is at least 99% sure of an attack (for uploaded alerts only a person's grade counts). | `tests/test_api.py`, `tests/test_settle.py` |
| **Approving something by mistake** | Whoever may decide on a case can undo its action, alone, in every case in which it stands. Who did it is in the audit trail before anything changes. | `tests/test_settle.py` |
| **Using rights one does not have** | Five roles, checked by the API on every request. Whoever signs in without having been given one may only upload, and grade and decide on their own uploads. The pages only hide buttons. The browser gets a one-hour token and keeps it in memory. | `tests/test_api.py`, `tests/test_auth.py`, `tests/test_web.py` |
| **Reading someone else's uploads** | Uploaded cases are visible to their owner and admins. Others get the same answer as for a case that does not exist. Visitors, and people without a role, see no internal errors and no names but their own. | `tests/test_api.py` |
| **Feeding in wrong training labels** | Grades on uploaded incidents, given in the app or with the file, count for that uploader's organisation only: not for another one, not for training, not when two models are compared. All other incidents can be graded only by people who were given a role. No uploaded incident is closed by the model alone, whatever it was taught. | `tests/test_api.py`, `tests/test_worker.py`, `tests/test_retrain.py`, `tests/test_score.py` |
| **Tricking a signed-in person into clicking** from another website | Only Hugging Face may show the app in a frame, and the page runs only its own scripts. | `tests/test_web.py` |
| **Overloading the app** | Size limits on requests and files, at most 5,000 rows per upload, 5 files a day and 50 incidents a file for people without a role, a limit on decisions and grades per minute, and a budget of calls, tokens and time per case. An uploader's grades have their other cases scored again twice at most, and the graded ones once, without an LLM call. | `tests/test_api.py`, `tests/test_llm_client.py` |
| **Promoting a bad model** | Only an admin can promote, only when four checks pass on the server, with rollback. | `tests/test_api.py` |
| **Leaked secrets** | Secrets live in the host's settings. gitleaks scans the whole history on every push. The metrics page needs its own token and shows totals only. | `.github/workflows/ci.yml`, `tests/test_api_metrics.py` |
| **Tampered dependencies** | The image is scanned with Trivy. Tools downloaded by the Kubernetes workflow are checked by SHA-256. | `.github/workflows/` |

The agents' text and the names in an uploaded file are shown as plain text, never as HTML, so they cannot put anything into the page. Every step of a case is written to an audit trail with the person's name.

## Uploaded data
Names, addresses and titles are replaced by numbers before anything is stored. Code columns such as `Category` or `ThreatFamily`
are kept as typed; the upload page lists them. Of a Microsoft Defender export only what fits GUIDE's columns is read: command
lines, mail subjects, display names and the rest are never stored. Cases that go to the agents are sent to Google's Gemini API in this form.

The names and incident ids as typed go back to the uploader's browser once, in the answer to the upload. Only that browser keeps
them, and the page shows them in place of the numbers. Everybody else, admins and agents included, sees the numbers. Signing out
deletes them from the browser; closing a page that was opened with a pasted token does not. Do not upload real company data to the
public demo.

## Open gaps
- **One person can use up the day's LLM quota.** Someone who uploads all they may in a day (5 files with 50 incidents each) needs
  about 1,000 requests, all that Gemini's free tier gives. New cases then wait; set `TRIAGECREW_DEFAULT_ROLE=viewer` to stop
  uploads.
- **The replacement numbers are not secret.** They come from an unkeyed hash, so someone who already suspects a value, such as a
  known email address, could confirm it.
- **The injection classifier misses some attacks, and the agents can be misled** ([results.md](results.md#agent-crew-and-guardrails)).
  With the classifier off, they sometimes noticed a planted text and took it as a sign that the alert is harmless. The attacks used
  for this test are synthetic. The output guard and the approval step are there for what gets through.
- **Nobody reads a case before an approval of another one settles it.** In our tests at most about 1 in 1,000 of the new ones was
  harmless, or 5 in 1,000 without the ten biggest organisations ([results.md](results.md#next-model-and-drift)). The action is then
  already in force on the same target, and one person can undo it.
- **The audit trail is protected by the code, not by the database.** Someone with the database password could change it.
- **Login tokens cannot be revoked one by one.** They expire; changing `TRIAGECREW_JWT_KEY` ends them all.
- **Rate limits are kept in memory,** so they reset on a restart and count per process.

## Reporting a problem
Use "Report a vulnerability" in this repository's Security tab. Please do not open a public issue for it.
