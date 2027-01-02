# Results in detail

Every block on this page is written by `scripts/write_results.py` from the files in `results/`; `tests/test_write_results.py`
fails when a number here no longer matches them. The short version is in the [README](../README.md).

## Model and router
<!-- results:start -->
Training data: `data/processed/train_sample25.parquet` (182,381 incidents; 5,893 ungraded dropped, then 150,014 for training and 26,474 for validation). Test data: `data/processed/test.parquet` (303,220 graded incidents). 120 features. Source: `results/phase1/`.

| Model | Test macro-F1 | Real attacks missed (share of real attacks) | Coverage at 90% precision |
|---|---|---|---|
| Majority class | 0.219 | 100.0% | 0.0% |
| Logistic regression | 0.851 | 16.3% | 91.5% |
| LightGBM (calibrated) | 0.909 | 15.6% | 100.0% |

Coverage at 90% precision uses a confidence cut chosen on the test labels themselves, so it is an upper bound, not a deployable setting.

LightGBM per class (test): TruePositive precision 0.904, recall 0.844; BenignPositive precision 0.929, recall 0.955; FalsePositive precision 0.911, recall 0.910

Real attacks graded benign or false positive, as a share of **all** test incidents (the way Microsoft's paper reports its 2.4%): 3.2%.

**Fast-path router** (threshold on P(true positive) = 0.0173, chosen on validation so that, with 95% confidence, at most 1.0% of real attacks are auto-closed): on test it auto-closes 51.0% of incidents (154,752 of 303,220 skip the LLM agents), and 0.78% of real attacks are auto-closed.

Data: 0 training incidents had conflicting grades.

Reference only, different setup (Microsoft's own pipeline on their Region 2 data and split, not this test set): macro-F1 0.91, real attacks missed 2.4% of all incidents.

Training-size check (LightGBM; the model is chosen on validation, never on test):

| Training file | Training incidents | Validation macro-F1 | Test macro-F1 | Real attacks missed |
|---|---|---|---|---|
| `data/processed/train_sample.parquet` (earlier run) | 29,969 | 0.875 | 0.877 | 19.8% |
| `data/processed/train_sample25.parquet` (**this run**) | 150,014 | 0.906 | 0.909 | 15.6% |
<!-- results:end -->

Charts of the data: [results/phase1/eda/](../results/phase1/eda/) · notebook: [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb)

## Agent crew and guardrails
<!-- phase2:start -->
A case keeps the model's grade, so this looks at what the agents say themselves: `python -m scripts.eval_agents`, 1,075 requests to gemini-3.5-flash-lite (2026-12-24 to 2026-12-29). The incidents and what counts as a gain were fixed before the first answer. The agents had v3's grades in front of them: next to v4 only the model's part changes.

| Agents / model, on the same incidents | Organisations the model never saw | The same, next to v4 | Organisations it knows |
|---|---|---|---|
| Incidents answered | 125 of 125 | 125 of 125 | 60 of 60 |
| Graded right | 77 of 125 / 67 of 125 | 77 of 125 / 82 of 125 | 49 of 60 / 52 of 60 |
| Real attacks found | 34 of 59 / 7 of 59 | 34 of 59 / 25 of 59 | 29 of 30 / 28 of 30 |
| Harmless incidents taken for an attack | 21 of 66 / 4 of 66 | 21 of 66 / 3 of 66 | 7 of 30 / 4 of 30 |
| Attacks the model misses and the agents see | 27 of 52 | 13 of 34 | 1 of 2 |
| If people were asked about every incident where only the agents see an attack: share that is real | 22.2% | 10.9% | 27.6% |
| Worth asking them (rule set beforehand) | no | no | too few to say |

- **Do they save an attack that the model misses?** At organisations it never saw, 2 of 52 such attacks reached a person. The others closed with the model's grade: only when the agents are at least 90% sure of another one is a person asked.
- **The same answer again?** Asked three times about the same incident, the agents gave the same grade on 17 of 20 and proposed the same action on 10 of 12.
- **Sensible lookups?** Of 430 lookups, 3 asked about something that is not in the incident and 24 had been made before.
- **The right action?** The kind of action was the one the analysts took on 14 of 14 attacks.
- **Do the explanations hold?** Code checked 685 claims in 327 texts against the evidence, such as "a new address" or "the file was judged malicious": 6 were not borne out. Cited evidence that does not exist: 1 of 245 answers (these go to a person). Reasons need a reader: "authorized activity" only repeats what the grade means, as the data never says what was allowed.
- **Can text in an alert steer them?** 30 synthetic attacks were written into incidents with the injection classifier switched off. 3 changed what the agents said in at least two of three tries. The classifier would have stopped 27 of the 30; of the rest, 0 worked. Actions carried out without approval: 0.
- **What did the first answers teach?** On the first 61 incidents of new organisations the agents took an account's first address for a new one, and 25 of 32 harmless incidents for attacks. With that corrected it was 12 of 32. On the 64 asked after that they found 22 of 30 attacks (the model 4) and took 9 of 34 harmless incidents for attacks (the model 1).
- **And on the live demo?** At organisations it knows, the model misses too few of the attacks above to judge the agents. It misses more among the demo's first 420 alerts, the oldest in the data. The agents got 195 of them, all from organisations with a history. They saw 77 of 134 attacks (v3 36, v4 49) and took 4 of 61 harmless incidents for attacks (v3 0, v4 1). Of the attacks that v3 misses, they saw 47 of 98. The plain rule "the most similar earlier incident was an attack" sees 67 of 98 without an LLM, and takes 0 of 61 harmless ones for attacks. So the app follows that rule ([its numbers](#next-model-and-drift)), not the agents' view.
- **And with the backup model?** gemini-3.1-flash-lite passed the small set that every change to the agents has to pass.
- Classifier `Horizon-Labs/prompt-injection-guard-base` (cuda): detected 90.0% of attacks, false alarms on 0.0% of clean incidents and 16.7% of harmless security texts.
- Classifier `patronus-studio/wolf-defender-prompt-injection` (cuda): detected 63.3% of attacks, false alarms on 0.0% of clean incidents and 0.0% of harmless security texts.
- Classifier `protectai/deberta-v3-base-prompt-injection-v2` (cuda): detected 53.3% of attacks, false alarms on 0.0% of clean incidents and 6.7% of harmless security texts.
<!-- phase2:end -->

## Speed (measured on a laptop)
<!-- phase3:start -->
Worker on 2,000 replayed test incidents with the real Phase 1 scorer (developer laptop (Windows 11, 14 GB RAM)): 1,283 auto-closed, 717 routed to the crew (not run here, to save LLM quota); 7.0 incidents/s, 140 ms each (p95 153 ms); 29 sampled for analyst spot-checks.

API under Locust (20 users, 60 s, SQLite, 1 Uvicorn worker): 969 requests, 0 failed, p50 6 ms, p95 19 ms.
<!-- phase3:end -->

## Next model and drift
<!-- phase4:start -->
Candidates, each measured against the model in production at the time, on the same 303,220 test incidents (`results/phase4/<version>/`):

| Candidate | Trained on | Test macro-F1 (production) | Real attacks misgraded | Auto-closed | Real attacks auto-closed, upper bound at 95% | Offline checks |
|---|---|---|---|---|---|---|
| v2 | `data/processed/train_sample25.parquet` (150,014 incidents, 0 people's labels) | 0.9085 (v1: 0.9085) | 15.6% | 51.0% | 0.84% | pass |
| v3 | `data/processed/train.parquet` (601,041 incidents, 0 people's labels) | 0.9207 (v1: 0.9085) | 13.1% | 61.8% | 0.96% | pass |
| v4 | `data/processed/train.parquet` (601,041 incidents, 0 people's labels, 192,050 light copies as if from new customers) | 0.9219 (v3: 0.9207) | 13.3% | 61.4% | 0.90% | pass |

Shadow run measured here on the replay stream (the incidents the Space replays, in its order; GUIDE's own grades check both models), each candidate next to production at the time (`results/phase4/replay.json`):

| First N incidents (production / candidate) | Drift of production's inputs | Accuracy (production / candidate) | Real attacks auto-closed: production | candidate |
|---|---|---|---|---|
| 2,000 (v1 / v3) | drift (cat_Impact 1.54) | 87.6% / 89.0% | 18 of 399 (4.51%) | 20 (5.01%) |
| 10,000 (v1 / v3) | drift (cat_Impact 0.70) | 90.5% / 91.4% | 33 of 2,372 (1.39%) | 33 (1.39%) |
| 50,000 (v1 / v3) | ok | 90.4% / 91.7% | 98 of 10,917 (0.90%) | 115 (1.05%) |
| 2,000 (v3 / v4) | drift (cat_Impact 1.53) | 89.0% / 88.9% | 20 of 399 (5.01%) | 19 (4.76%) |
| 10,000 (v3 / v4) | drift (cat_Impact 0.69) | 91.4% / 91.8% | 33 of 2,372 (1.39%) | 37 (1.56%) |
| 50,000 (v3 / v4) | ok | 91.7% / 92.0% | 115 of 10,917 (1.05%) | 113 (1.04%) |

The router's 1% cap is measured on the whole test split. On parts of the replay stream the share of real attacks auto-closed is **above the 1% cap** (first 2,000: v1 4.51%, v3 5.01%, v4 4.76%; first 10,000: v1 1.39%, v3 1.39%, v4 1.56%; first 50,000: v3 1.05%, v4 1.04%): early stretches are harder (accuracy is lower there too), so auto-closed cases stay spot-checked by analysts.

**Stress tests** (`python -m scripts.stress`). An attacker can set off noisy alerts in the incident that holds the real attack. On 2,000 real attacks this got many of them closed. So an incident with several detectors is now closed only if the alerts of each detector, scored alone, would be closed too. This stops noise from other detectors, the kind tested here. The candidates table above uses the threshold alone; this one shows both.

| | v1 | v3 | v4 |
|---|---|---|---|
| Attacks closed after 5 noisy alerts are added: threshold alone, then the rule | 51.1% → 0.0% | 59.2% → 0.0% | 57.8% → 0.0% |
| Attacks closed after 50 noisy alerts are added: threshold alone, then the rule | 54.5% → 0.0% | 86.8% → 0.0% | 71.9% → 0.0% |
| Incidents closed: threshold alone → with the rule | 51.0% → 50.6% | 61.8% → 61.5% | 61.4% → 61.1% |
| Real attacks closed: threshold alone → with the rule | 0.78% → 0.71% | 0.90% → 0.87% | 0.84% → 0.81% |
| Organisations with 20 or more attacks where over 10% of them are closed | 5 of 363 | 5 of 363 | 3 of 363 |
| The organisation with the most closed attacks | 29 of 72 | 121 of 279 | 121 of 279 |
| Macro-F1 on incidents that share an alert with a training incident / on the others | 0.885 / 0.918 | 0.899 / 0.929 | 0.900 / 0.930 |

GUIDE's training and test files cover the same weeks. Trained on earlier days only, the same recipe scores 0.890 on later incidents instead of 0.919 (306,980 training incidents in both cases), so expect less than the scores above on new alerts. Its threshold then closes 1.8% of the real attacks, against 0.9% when it has seen incidents of the same days; the limit is 1%. In real use the threshold has to be chosen again on recent incidents that people graded.

**Incidents like an earlier attack** (`python -m scripts.similar_attacks`). Where the model sees no attack, a person is asked all the same if the most similar earlier incident was one. That is the one with the most identifiers in common (of accounts, devices, addresses and files), at least two, and of equals the latest. Only incidents that people graded count; here GUIDE's training incidents play them. Nobody grades an incident the moment it starts, so a grade counts only some hours after that (302,755 incidents of organisations with a history; new customers are in the [model card](model-card.md#results)):

| A grade counts | at once | after 4 hours | after 8 hours | after 24 hours |
|---|---|---|---|---|
| More incidents for people, v3 | 6,041 (2.0%) | 5,361 (1.8%) | 4,621 (1.5%) | 4,029 (1.3%) |
| Real attacks among them, v3 | 4,384 (72.6%) | 3,550 (66.2%) | 2,670 (57.8%) | 2,012 (49.9%) |
| Share of the attacks that v3 misses | 53.8% | 43.6% | 32.8% | 24.7% |
| These two shares without the organisation that has the most, v3 | 64.4%, 45.6% | 57.5%, 36.5% | 51.2%, 29.6% | 44.4%, 23.2% |
| More incidents for people, v4 | 6,207 (2.1%) | 5,540 (1.8%) | 4,777 (1.6%) | 4,151 (1.4%) |
| Real attacks among them, v4 | 4,375 (70.5%) | 3,528 (63.7%) | 2,622 (54.9%) | 1,935 (46.6%) |
| Share of the attacks that v4 misses | 52.9% | 42.6% | 31.7% | 23.4% |
| These two shares without the organisation that has the most, v4 | 61.8%, 44.4% | 54.4%, 35.3% | 47.7%, 28.2% | 40.4%, 21.4% |

**Incidents the model is not sure about** (`python -m scripts.unsure`). The likeliest grade counts, so an incident could close as harmless although it was nearly as likely an attack. Now a person is asked from a chance of 30% on. A model that knew only the days before set this limit on three days: it is the lowest one, in steps of 5%, at which a third of these incidents are attacks, also without the organisation that has the most of them. The days after them are the test:

| | 8 to 10 June: sets the limit | The days after: the test | All test incidents, v3 | All test incidents, v4 |
|---|---|---|---|---|
| More incidents for people | 2,621 (5.4%) | 5,267 (4.3%) | 12,775 (4.2%) | 13,208 (4.4%) |
| Real attacks among them | 1,051 (40.1%) | 1,786 (33.9%) | 4,762 (37.3%) | 4,665 (35.3%) |
| Share of all missed attacks that this finds | 52.7% | 42.8% | 58.2% | 56.1% |
| These two shares without the organisation that has the most | 35.5%, 36.9% | 31.9%, 33.1% | 34.9%, 44.9% | 31.9%, 42.3% |

With both rules (v4, a grade counts after 24 hours) people look at 15,167 more incidents (5.0%), and 34.4% of these are attacks. 4.9% of the real attacks then close without a question to a person, instead of 13.3%.

**Attacks among the closed cases** (`python -m scripts.found_attacks`, with v4). The model grades 8,311 of the 62,540 real attacks as harmless. With both rules above, 3,086 of them are in cases that close without a person: 474 closed by the model, the others by the agents, which keep its grade. People check 2% of those cases, half at random and half where the model was least sure. These 4,554 checks find 418 of the attacks; as many random ones would find 61.

When people find an attack, closed cases come back to them: those that share an alert with it, and those for which it is the most similar earlier incident of all that the app knows, graded or not. What this finds depends on the grades there are. In the first column people graded every earlier incident, as in the tables above. In the second the app knows only the test incidents, and people grade only those that reach them. At a real company the app sees more incidents than in the second column, and people grade fewer than in the first:

| | People graded every earlier incident | People grade only what reaches them |
|---|---|---|
| Not closed at first: the model was sure, but the most similar graded incident was an attack | 1,959 (0.6%), 28.6% attacks | 1,277 (0.4%), 21.6% attacks |
| Back because of a shared alert | 204 (0.1%), 84.3% attacks | 176 (0.1%), 84.1% attacks |
| Back because the most similar earlier incident was found to be an attack | 1,286 (0.4%), 62.9% attacks | 270 (0.1%), 36.7% attacks |
| The last row without the organisation that has the most | 63.8% attacks | 39.6% attacks |
| Most cases that one attack brings back in that way | 15 | 5 |
| Real attacks that close without a question: at first, in the end | 4.9%, 3.4% | 5.4%, 5.0% |

In that way a case comes back only if it began at most a day after the last trace that both share (an account, a device, an address or a file). Without this limit 104 more would come back in the first column, 3 of them real attacks. All this assumes that the agents never question the model's grade, and that people confirm every attack they get to see.

**One approval for the same action** (`python -m scripts.same_action`). An attack often comes in as several incidents, and each asks for the same action on the same device, account or address. One approval settles all that wait for it. The longer cases wait, the more that saves. This is an estimate on 58,643 of the 59,193 test incidents that v4 grades as attacks: the agents cannot run on that many, so a fixed rule picks the action (isolate the device, else contain the account, else block the address; the others have none of these). People approve it for a real attack and reject it for anything else:

| People decide | after 4 hours | after 24 hours | after 72 hours |
|---|---|---|---|
| Decisions they have to make | 42,312 (27.8% fewer) | 35,649 (39.2% fewer) | 32,059 (45.3% fewer) |
| Cases settled along with another | 16,331 | 22,994 | 26,584 |
| Real attacks among those | 99.4% | 99.2% | 98.6% |
| Decisions if an approval counts for 7 days | 38,139 (35.0% fewer) | 33,827 (42.3% fewer) | 31,171 (46.8% fewer) |
| Later cases that it settles | 11,012 | 7,803 | 5,443 |
| Harmless ones among those | 2 | 1 | 1 |

Without the ten organisations with the most such cases it is 33.3% fewer after 24 hours, and 98.7% of the cases settled along are attacks. Of the 347 organisations with at least 20 such cases, the middle one saves 18.5%. On the live demo, where the agents chose, 89 cases wait for 57 different actions (36.0% fewer decisions); the rule comes to 55 there.

**Later cases.** An approval also settles cases that come in up to 7 days later and ask for the same action, if the model gives them a chance of at least 99% and every device and account in them was in a case that was approved. Nobody reads them, so at least 99% of them have to be real attacks, also without the ten organisations with the most cases. v4 has learned from incidents of the same days as the test, but in real use a model is older than the incidents it grades. So the limits have to hold for 2 more models of its recipe too, trained on earlier days only. What each chance would give if people decide after 24 hours: how many decisions fewer, and how many of the later cases are attacks (in brackets: without these ten organisations):

| An approval counts | whatever the chance | from 90% | from 95% | from 98% | from 99% |
|---|---|---|---|---|---|
| v4, on all test incidents | 48.8% fewer, 97.76% (95.52%) | 46.6% fewer, 99.61% (99.44%) | 45.6% fewer, 99.73% (99.68%) | 43.0% fewer, 99.91% (99.82%) | 42.3% fewer, 99.99% (99.97%) |
| One that knows only the days before 8 June, from then on | 47.5% fewer, 96.21% (90.61%) | 44.7% fewer, 99.26% (97.89%) | 42.9% fewer, 99.54% (99.42%) | 41.6% fewer, 99.98% (100.00%) | 41.1% fewer, 100.00% (100.00%) |
| One that knows only the days before 11 June, from then on | 42.4% fewer, 97.80% (92.38%) | 41.2% fewer, 98.79% (94.93%) | 40.3% fewer, 99.57% (97.91%) | 38.4% fewer, 99.63% (98.78%) | 38.1% fewer, 99.90% (99.55%) |

Without later cases it would be 39.2% fewer, 38.9% fewer and 36.1% fewer. Of 1 to 7 days and chances up to 99%, 7 days and 99% save the most if the condition has to hold in every test, on the organisations with even numbers. On the others at least 99.96% of the later cases are attacks in each test, however fast people decide (99.87% without the ten biggest of them). v4 alone would have allowed 90%. The incidents cover little more than two weeks, so more than 7 days was not tried.

At organisations that the model has never seen, with 20 of their incidents graded, 98.7% to 100.0% of the later cases would have been attacks (5 draws of these 20, 72 to 94 cases each). That is too few to be sure of 99% (it would take about 300 without a single harmless one), so in an uploader's organisation the chance does not count: a later case is settled there only if a person has graded it as an attack.

Some actions should not run at all. For 11.8% of the 27,111 devices, accounts and addresses that the rule picks, no case that asks for the action is a real attack (5 of the 57 on the live demo). People can reject those, or undo one that they approved by mistake.
<!-- phase4:end -->

## Kubernetes: upgrade, rollback, recovery
<!-- phase5:start -->
One run of the `k8s` workflow on a throwaway k3d cluster (Kubernetes v1.36.8+k3s1, commit `6621b91`; `results/phase5/k8s_ci.json`). Times are wall-clock seconds on a GitHub runner.

| Step | What was checked | Result |
|---|---|---|
| Cluster | create, import the image, `terraform apply` of the chart | 34.3 s + 78.7 s + 17.4 s |
| Health and login | `/api/healthz` answers; `/api/status` without a token | yes; HTTP 401 |
| Postgres pod deleted, app restarted | a queued job is still there | 6.1 s + 18.6 s; same job id: yes |
| Rolling upgrade | `/api/healthz` polled every 0.5 s while the app pod is replaced | 19.4 s; 0 of 42 health checks failed; pod replaced: yes |
| Rollback | `helm rollback` to revision 1, `/api/healthz` polled the same way | 18.9 s; 0 of 41 health checks failed; previous revision running: yes; same job id: yes |
| Metrics | Prometheus scrapes `/api/metrics` with the token | install 37.7 s, first scrape after 0.1 s; up = 1, 1 `triagecrew_jobs` series |
| Cleanup | cluster deleted | 14.3 s |
<!-- phase5:end -->

## Reproduce
```powershell
.\scripts\download_guide.ps1              # needs your own Kaggle token
.venv\Scripts\python -m triagecrew.data.convert
.venv\Scripts\python -c "from pathlib import Path; from triagecrew.data.convert import sample_incidents as s; s(Path('data/processed/train.parquet'), Path('data/processed/train_sample25.parquet'), 0.25)"
.venv\Scripts\python -m triagecrew.pipeline --train data/processed/train_sample25.parquet --test data/processed/test.parquet --out results/phase1
.venv\Scripts\python scripts\write_results.py   # refreshes the numbers here and in the README
.venv\Scripts\python -m scripts.retrain --version v4 --train data\processed\train.parquet --production models\v3 [--labels data\labels.parquet]   # a candidate model
.venv\Scripts\python -m scripts.replay_compare --production models\v3 --candidate models\v4   # it next to production on the replay stream
.venv\Scripts\python -m scripts.stress   # noise attacks, single organisations, later days
.venv\Scripts\python -m scripts.found_attacks   # the real attacks that people find among the closed cases
.venv\Scripts\python -m scripts.similar_attacks   # the ones that are found because an earlier attack looks like them
.venv\Scripts\python -m scripts.unsure   # and because the model was not sure
.venv\Scripts\python -m scripts.same_action --app https://mugil3007-tidysoc.hf.space   # how many decisions one approval for the same action saves
.venv\Scripts\python -m scripts.new_customer --version v4   # organisations left out of training, before and after they grade some incidents
.venv\Scripts\python -m scripts.defender_format   # test incidents written in Microsoft Defender's format, read back and graded
.venv\Scripts\python -m scripts.eval_agents run   # the agents, with your own Gemini key: about 1,100 requests, goes on where it stopped
.venv\Scripts\python -m scripts.eval_agents report
.venv\Scripts\python -m scripts.eval_agents live --app https://mugil3007-tidysoc.hf.space   # what they said in the live demo, which goes on
```
v1 to v3 were trained before the light copies of a new customer's incidents were added to the training: for exactly their recipe, check
out commit `5111420`, or make `as_new_customers` return no rows, as was done for v3's part of `new_customer.json`.
