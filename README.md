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
Training data: `data/processed/train_sample.parquet` (36,423 incidents; 1,165 ungraded dropped, then 29,969 for training and 5,289 for validation). Test data: `data/processed/test.parquet` (303,220 graded incidents). 114 features. Source: `results/phase1/`.

| Model | Test macro-F1 | Real attacks missed (share of real attacks) | Coverage at 90% precision |
|---|---|---|---|
| Majority class | 0.219 | 100.0% | 0.0% |
| Logistic regression | 0.828 | 18.4% | 85.6% |
| LightGBM (calibrated) | 0.877 | 19.8% | 98.0% |

Coverage at 90% precision uses a confidence cut chosen on the test labels themselves, so it is an upper bound, not a deployable setting.

LightGBM per class (test): TruePositive precision 0.857, recall 0.802; BenignPositive precision 0.902, recall 0.942; FalsePositive precision 0.894, recall 0.868

Real attacks graded benign or false positive, as a share of **all** test incidents (the way Microsoft's paper reports its 2.4%): 4.1%.

**Fast-path router** (threshold on P(true positive) = 0.0162, chosen on validation so that at most 1.0% of real attacks are auto-closed): on test it auto-closes 53.9% of incidents (163,456 of 303,220 skip the LLM agents), and 1.46% of real attacks are auto-closed. This is **above the 1.0% cap** that held on validation (0.93% of real attacks on 5,289 validation incidents): the validation set is too small for the cap to be reliable.

Data: 0 training incidents had conflicting grades.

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
