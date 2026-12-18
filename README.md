# triagecrew

Multi-agent security alert triage. An ML model grades each incident (true positive / benign positive / false positive), a router auto-closes clear noise, LLM agents investigate and explain the rest, and a human approves any action.

- Data: [Microsoft GUIDE](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction) (real, anonymised incidents labelled by security analysts; CDLA-Permissive-2.0).
- Modelled on: Microsoft Copilot for Security, Guided Response ([paper](https://arxiv.org/abs/2407.09017)).
- Architecture: [docs/architecture.png](docs/architecture.png) · Design: [docs/superpowers/specs/](docs/superpowers/specs/) · Data facts: [docs/data-notes.md](docs/data-notes.md)

## Status
- Phase 1 (data, model, router): done on a 25% training sample (an earlier 5% run is kept for comparison); the full-data run became Phase 4's candidate v3.
- Phase 2 (agent crew): done: built, live-evaluated, red-teamed and security-reviewed.
- Phase 3 (product): live at https://mugil3007-triagecrew.hf.space: a read-only demo for visitors, Hugging Face sign-in with roles, upload of your own alerts (pseudonymised, visible only to you); API under /api. CI on every push: tests on SQLite and Postgres, secret scan, image scan, Compose test; deploys after CI passes.
- Phase 4 (MLOps loop): done: people's corrections become labels; drift (PSI) of the model's inputs every day; a model registry with the production model and candidates; a candidate shadow-scores live incidents without routing anything; retraining (weighted people's labels, held out of the test split); promotion only by an admin and only when four checks pass on the server, rollback in one click; the console says when a retrain is worth it. Runbook: [docs/runbooks/model-promotion.md](docs/runbooks/model-promotion.md). Live: v3 shadows v1 and waits for its 200-incident shadow run before it can be promoted.
- Phase 5 (enterprise ops): built and measured in CI. A Helm chart (`deploy/helm/triagecrew`) deployed by Terraform (`deploy/terraform`) onto a throwaway k3s cluster that the `k8s` workflow creates, upgrades, rolls back, scrapes with Prometheus and deletes on every push; `/api/metrics` (bearer token, off unless `METRICS_TOKEN` is set); alert rules with `promtool` unit tests (the workflow runs them); a runbook per alert. There is no always-on cluster: the live app is still the Hugging Face Space. The Grafana Cloud dashboard, alerts and email (`deploy/monitoring/README.md`) watch the live Space; for a copy of your own, `docker compose --profile monitoring up -d` starts open source Prometheus and Grafana with the same dashboard and alert rules, no account needed. Measured numbers: [Phase 5 results](#phase-5-results-enterprise-ops-measured-in-ci).
- Phase 6 (making it visible): not started.

[![k8s](https://github.com/mugil0095/triagecrew/actions/workflows/k8s.yml/badge.svg?branch=main)](https://github.com/mugil0095/triagecrew/actions/workflows/k8s.yml) Cluster, upgrade, rollback and scrape checks run in CI; the badge shows the latest run on `main`.

Where Phase 5 lives: chart `deploy/helm/triagecrew`, Terraform `deploy/terraform`, alerts and Grafana `deploy/monitoring/README.md`, runbooks `docs/runbooks/`.

## Phase 1 results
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

EDA figures: [results/phase1/eda/](results/phase1/eda/) · notebook: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb)

## Phase 2 results (agent crew)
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

## Phase 3 results (product, measured locally)
<!-- phase3:start -->
Worker on 2,000 replayed test incidents with the real Phase 1 scorer (developer laptop (Windows 11, 14 GB RAM)): 1,283 auto-closed, 717 routed to the crew (not run here, to save LLM quota); 7.0 incidents/s, 140 ms each (p95 153 ms); 29 sampled for analyst spot-checks.

API under Locust (20 users, 60 s, SQLite, 1 Uvicorn worker): 969 requests, 0 failed, p50 6 ms, p95 19 ms.
<!-- phase3:end -->

## Phase 4 results (MLOps loop, measured)
<!-- phase4:start -->
Candidates, each measured against production (v1) on the same 303,220 test incidents (`results/phase4/<version>/`):

| Candidate | Trained on | Test macro-F1 (production) | Real attacks misgraded | Auto-closed | Real attacks auto-closed, upper bound at 95% | Offline checks |
|---|---|---|---|---|---|---|
| v2 | `data/processed/train_sample25.parquet` (150,014 incidents, 0 people's labels) | 0.9085 (v1: 0.9085) | 15.6% | 51.0% | 0.84% | pass |
| v3 | `data/processed/train.parquet` (601,041 incidents, 0 people's labels) | 0.9207 (v1: 0.9085) | 13.1% | 61.8% | 0.96% | pass |

Shadow run measured here on the replay stream (the incidents the Space replays, in its order; GUIDE's own grades check both models), v3 next to production v1 (`results/phase4/replay.json`):

| First N incidents | Drift of production's inputs | Accuracy (production / candidate) | Real attacks auto-closed: production | candidate |
|---|---|---|---|---|
| 2,000 | drift (cat_Impact 1.54) | 87.6% / 89.0% | 18 of 399 (4.51%) | 20 (5.01%) |
| 10,000 | drift (cat_Impact 0.70) | 90.5% / 91.4% | 34 of 2,372 (1.43%) | 33 (1.39%) |
| 50,000 | ok | 90.4% / 91.7% | 102 of 10,917 (0.93%) | 117 (1.07%) |

The router's 1% cap is measured on the whole test split. On parts of the replay stream the share of real attacks auto-closed is **above the 1% cap** (first 2,000: v1 4.51%, v3 5.01%; first 10,000: v1 1.43%, v3 1.39%; first 50,000: v3 1.07%): early stretches are harder (accuracy is lower there too), so auto-closed cases stay spot-checked by analysts.
<!-- phase4:end -->

## Phase 5 results (enterprise ops, measured in CI)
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

## Run it
```powershell
py -3.12 -m venv .venv; .venv\Scripts\pip install -e .[dev]
.venv\Scripts\python -m pytest
.\scripts\download_guide.ps1              # needs your own Kaggle token
.venv\Scripts\python -m triagecrew.data.convert
.venv\Scripts\python -c "from pathlib import Path; from triagecrew.data.convert import sample_incidents as s; s(Path('data/processed/train.parquet'), Path('data/processed/train_sample25.parquet'), 0.25)"
.venv\Scripts\python -m triagecrew.pipeline --train data/processed/train_sample25.parquet --test data/processed/test.parquet --out results/phase1
.venv\Scripts\python scripts\write_results.py   # refreshes the results blocks above
.venv\Scripts\python -m scripts.retrain --version v4 [--labels data\labels.parquet]   # a candidate (Phase 4)
.venv\Scripts\python -m scripts.replay_compare --candidate models\v4   # it next to production on the replay stream
```

Run the product locally (`TRIAGECREW_JWT_KEY` = any secret of 32+ characters you choose): one process serves the
console at http://localhost:7860 and the API at /api, and runs the worker when the GUIDE evidence is present.
```powershell
.venv\Scripts\python -m triagecrew.serve
.venv\Scripts\python -m triagecrew.replay --limit 200 --speed 2       # feed incidents
.venv\Scripts\python -m triagecrew.api.token_cli --sub alice --role approver   # a console token
```
Deployment (free Hugging Face Space + Neon Postgres, or your own VM): `deploy/README.md`.
