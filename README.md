# triagecrew

Multi-agent security alert triage. An ML model grades each incident (true positive / benign positive / false positive), a router auto-closes clear noise, LLM agents investigate and explain the rest, and a human approves any action.

- Data: [Microsoft GUIDE](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction) (real, anonymised incidents labelled by security analysts; CDLA-Permissive-2.0).
- Modelled on: Microsoft Copilot for Security, Guided Response ([paper](https://arxiv.org/abs/2407.09017)).
- Architecture: [docs/architecture.png](docs/architecture.png) · Design: [docs/superpowers/specs/](docs/superpowers/specs/) · Data facts: [docs/data-notes.md](docs/data-notes.md)

## Status
- Phase 1 (data, model, router): done on a 5% training sample; full-data training run (Colab) not done yet.
- Phases 2-6 (agent crew, product, deployment, MLOps loop, enterprise ops): not started.

## Phase 1 results
<!-- results:start -->
Trained on a 5% incident sample of GUIDE train (29,969 incidents for training, 5,289 for validation); tested on the **full** GUIDE test split (303,220 incidents). 114 features. Source: `results/phase1/`.

| Model | Test macro-F1 | Real attacks missed (share of real attacks) | Coverage at 90% precision |
|---|---|---|---|
| Majority class | 0.219 | 100.0% | 0.0% |
| Logistic regression | 0.825 | 18.8% | 85.2% |
| LightGBM (calibrated) | 0.881 | 19.2% | 98.7% |

LightGBM per class (test): TruePositive precision 0.867, recall 0.808; BenignPositive precision 0.912, recall 0.931; FalsePositive precision 0.880, recall 0.891

Real attacks graded benign or false positive, as a share of **all** test incidents (the way Microsoft's paper reports its 2.4%): 4.0%.

**Fast-path router** (threshold on P(true positive) = 0.0152, chosen on validation so that at most 1.0% of real attacks are auto-closed): on test it auto-closes 47.8% of incidents (144,987 of 303,220 skip the LLM agents), and 0.96% of real attacks are auto-closed.

Data: 1,165 sampled training incidents had no grade and were dropped; 0 had conflicting grades.

Reference only, different setup (Microsoft's own pipeline on their Region 2 data and split, not this test set): macro-F1 0.91, real attacks missed 2.4% of all incidents.
<!-- results:end -->

EDA figures: [results/phase1/eda/](results/phase1/eda/) · notebook: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb)

## Run it
```powershell
py -3.12 -m venv .venv; .venv\Scripts\pip install -e .[dev]
.venv\Scripts\python -m pytest
.\scripts\download_guide.ps1              # needs your own Kaggle token
.venv\Scripts\python -m triagecrew.data.convert
.venv\Scripts\python -m triagecrew.pipeline --train data/processed/train_sample.parquet --test data/processed/test.parquet --out results/phase1
.venv\Scripts\python scripts\write_results.py   # refreshes the results block above
```
