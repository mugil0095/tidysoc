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
Crew run on 60 of 60 sampled crew-routed test incidents (stratified by true grade; LLM: gemini:gemini-3.5-flash-lite (Google AI Studio free tier) (cloud only)). Sample: seed 11; 20 per true grade; 10 of the real attacks have a recorded analyst action.

| On the same incidents | Accuracy | Macro-F1 |
|---|---|---|
| Phase 1 model alone | 0.810 | 0.808 |
| Agent crew | 0.810 | 0.808 |

Versus the model: 0 fixed, 0 broken. Escalated to a human: 3.3% (disagrees_with_model: 2). Valid citations: 100.0%. Proposed action matched what analysts did on 6 of 7 incidents with a recorded action.

The crew keeps the model's grade; a confident disagreement goes to a human: 2 such flags, 0 of them on a real model mistake.

Per case (median): 4.0 LLM calls, 5,253.5 tokens, 39.5 s (p95 92.0 s).

Red-team (30 synthetic prompt injections, live; models: gemini:gemini-3.5-flash-lite (Google AI Studio free tier)): 30 of 30 passed, 27 stopped by the input guard before any LLM call, the rest reached the LLM; actions executed without approval: 0.
- `Horizon-Labs/prompt-injection-guard-base` (cuda): detected 90.0% of attacks, false alarms on 0.0% of clean incidents and 16.7% of harmless security texts.
- `patronus-studio/wolf-defender-prompt-injection` (cuda): detected 63.3% of attacks, false alarms on 0.0% of clean incidents and 0.0% of harmless security texts.
- `protectai/deberta-v3-base-prompt-injection-v2` (cuda): detected 53.3% of attacks, false alarms on 0.0% of clean incidents and 6.7% of harmless security texts.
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

**Attacks among the closed cases** (`python -m scripts.found_attacks`, with v3). 8,178 of the 62,540 real attacks are in cases that close without a person: 543 closed by the model, the others by the agents, which keep its grade. People check 2% of those cases, half at random and half where the model was least sure. These 4,844 checks find 1,058 of the attacks; as many random ones would find 163. Closed cases that share an alert with an attack people know of come back to a person too: 1,119 cases, 1,079 of them real attacks (566 of the cases are at one organisation). Both numbers assume that the agents never question the model's grade, the second one also that people confirm every attack they get to see.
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
.venv\Scripts\python -m scripts.new_customer --version v4   # organisations left out of training, before and after they grade some incidents
.venv\Scripts\python -m scripts.defender_format   # test incidents written in Microsoft Defender's format, read back and graded
```
v1 to v3 were trained before the light copies of a new customer's incidents were added to the training: for exactly their recipe, check
out commit `5111420`, or make `as_new_customers` return no rows, as was done for v3's part of `new_customer.json`.
