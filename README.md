# triagecrew

Multi-agent security alert triage. An ML model grades each incident (true positive / benign positive / false positive), a router auto-closes clear noise, LLM agents investigate and explain the rest, and a human approves any action.

- Data: [Microsoft GUIDE](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction) (real, anonymised incidents labelled by security analysts; CDLA-Permissive-2.0).
- Modelled on: Microsoft Copilot for Security, Guided Response ([paper](https://arxiv.org/abs/2407.09017)).
- Architecture: [docs/architecture.png](docs/architecture.png) · Design: [docs/superpowers/specs/](docs/superpowers/specs/) · Data facts: [docs/data-notes.md](docs/data-notes.md)

## Status
- Phase 1 (data, model, router): done on a 25% training sample (an earlier 5% run is kept for comparison); full-data training run (Colab) not done yet.
- Phase 2 (agent crew): done: built, live-evaluated, red-teamed and security-reviewed.
- Phase 3 (product): live at https://mugil3007-triagecrew.hf.space: a read-only demo for visitors, Hugging Face sign-in with roles, upload of your own alerts (pseudonymised, visible only to you); API under /api. CI on every push: tests on SQLite and Postgres, secret scan, image scan, Compose test; deploys after CI passes.
- Phases 3-6 (product, deployment, MLOps loop, enterprise ops): not started.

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

## Run it
```powershell
py -3.12 -m venv .venv; .venv\Scripts\pip install -e .[dev]
.venv\Scripts\python -m pytest
.\scripts\download_guide.ps1              # needs your own Kaggle token
.venv\Scripts\python -m triagecrew.data.convert
.venv\Scripts\python -c "from pathlib import Path; from triagecrew.data.convert import sample_incidents as s; s(Path('data/processed/train.parquet'), Path('data/processed/train_sample25.parquet'), 0.25)"
.venv\Scripts\python -m triagecrew.pipeline --train data/processed/train_sample25.parquet --test data/processed/test.parquet --out results/phase1
.venv\Scripts\python scripts\write_results.py   # refreshes the results block above
```

Run the product locally (`TRIAGECREW_JWT_KEY` = any secret of 32+ characters you choose): one process serves the
console at http://localhost:7860 and the API at /api, and runs the worker when the GUIDE evidence is present.
```powershell
.venv\Scripts\python -m triagecrew.serve
.venv\Scripts\python -m triagecrew.replay --limit 200 --speed 2       # feed incidents
.venv\Scripts\python -m triagecrew.api.token_cli --sub alice --role approver   # a console token
```
Deployment (free Hugging Face Space + Neon Postgres, or your own VM): `deploy/README.md`.
