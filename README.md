# triagecrew

Multi-agent security alert triage. An ML model grades each incident (true positive / benign positive / false positive), a router auto-closes clear noise, LLM agents investigate and explain the rest, and a human approves any action.

- Data: [Microsoft GUIDE](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction) (1M real, anonymised incidents labelled by security analysts).
- Modelled on: Microsoft Copilot for Security, Guided Response ([paper](https://arxiv.org/abs/2407.09017)).
- Architecture: [docs/architecture.png](docs/architecture.png) · Design: [docs/superpowers/specs/](docs/superpowers/specs/)

## Status
Phase 1 (data, model, router): code and tests done on synthetic data; **real-data run pending** (dataset download needs the owner's go-ahead).

## Phase 1 results
Not yet run on GUIDE. This table is filled only from `results/phase1/metrics.json` and `router.json`; no number is typed in by hand.

| Model | Test macro-F1 | TP missed rate | Coverage at 90% precision |
|---|---|---|---|
| Majority class | pending | pending | pending |
| Logistic regression | pending | pending | pending |
| LightGBM (calibrated) | pending | pending | pending |

Reference only, different setup (Microsoft's own pipeline, their Region 2 data and split): macro-F1 0.91.

## Run it
```powershell
py -3.12 -m venv .venv; .venv\Scripts\pip install -e .[dev]
.venv\Scripts\python -m pytest
.\scripts\download_guide.ps1              # needs your own Kaggle token
.venv\Scripts\python -m triagecrew.data.convert
.venv\Scripts\python -m triagecrew.pipeline --train data/processed/train_sample.parquet --test data/processed/test.parquet --out results/phase1
```
