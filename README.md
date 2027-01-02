# <img src="web/src/icon.svg" width="34" alt=""> TidySOC

[![ci](https://github.com/mugil0095/tidysoc/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mugil0095/tidysoc/actions/workflows/ci.yml)
[![k8s](https://github.com/mugil0095/tidysoc/actions/workflows/k8s.yml/badge.svg?branch=main)](https://github.com/mugil0095/tidysoc/actions/workflows/k8s.yml)

Security teams get far more alerts than they can read, and most are harmless. TidySOC sorts them: a model grades each
incident, clear noise is closed, AI agents investigate the rest and explain what they found, and **a person approves every
action**.

**[Open the live demo](https://mugil3007-tidysoc.hf.space)**: no account needed. Every block on the first page is one real, anonymised alert.

![The first page of the live demo: 1,000 alerts came in, 135 need a person. Next to them is one that waits for a decision](docs/app.png)

![How an alert moves through TidySOC](docs/architecture.png)

## Results
<!-- headline:start -->
| Question | Measured answer |
|---|---|
| Does the model grade incidents well? | Macro-F1 **0.922** on 303,220 test incidents (logistic regression 0.862, always guessing the most common grade 0.219) |
| How much noise does it close by itself? | **61.1%** of incidents, with 0.81% of real attacks closed by mistake (the limit is 1.0%) |
| Do the agents' explanations hold? | **6 of 685** claims that code can check were wrong. Asked three times, the agents gave the same grade on 17 of 20 incidents. Their action was the analysts' on 14 of 14 attacks |
| Can a poisoned alert trick it? | **0 of 30** synthetic prompt injections steered the agents; with the classifier that looks for them switched off, 3 did. 0 actions ran without approval |
| Can noise hide a real attack? | With 50 noisy alerts from another detector added, 71.9% of attacks were closed unseen. A second closing rule brought that to **0.0%** |
| Does it stay up while it is updated? | 0 of 42 health checks failed during a Kubernetes upgrade, 0 of 41 during the rollback |

The model numbers are those of v4, which runs in the live demo. A fresh install starts with v1, which scores a little lower: see the [model card](docs/model-card.md).

**Where it falls short**

- **It is weak on organisations it has never seen:** macro-F1 0.621 instead of 0.922, and 54.4% of their real attacks graded as harmless (557 test incidents). It closes only 2.9% of their incidents by itself, so nearly all still reach the agents.
- **A new customer has to teach it first.** Where it knows neither the organisation nor its detectors, macro-F1 is 0.509. Once people there have graded 5 of their own incidents it is 0.822, and with an export of 50 that they had graded before it is 0.854 (measured on 285 organisations left out of training). It then still grades 18.8% of their real attacks as harmless, and 10.3% close without a question to a person. The agents look at every uploaded incident without a grade, but only 2 of 52 attacks that v3 missed reached a person that way.
- The model still grades 13.3% of real attacks as harmless. A person is asked all the same if it gives an attack a chance of 30% or more, if the most similar earlier incident was an attack, or if the agents are very sure of one. If people take a day to grade an incident, the first two rules bring 62.9% of the missed attacks to a person. That is 5.0% more incidents to look at, and 34.4% of them are attacks. The other missed ones, 4.9% of all real attacks, close without a question. Some come back when people find an attack that shares an alert with them or is most like them, which leaves 3.4%. All this counts on a grade for every earlier incident. If people grade only what reaches them, 5.4% close without a question, and 5.0% in the end.
- The 1.0% limit holds on the whole test set, not for every organisation (121 of 279 real attacks closed in the worst-hit one) or every stretch of time: in the first 2,000 replayed incidents, 19 of 399 real attacks (4.8%) were closed by mistake. That is why people spot-check closed cases.
- **New alerts will score lower.** The test data covers the same weeks as the training data. Trained on earlier days only, the same recipe drops from 0.919 to 0.890, and closes 1.8% of the real attacks instead of 0.9%. In real use the threshold has to be chosen again on recent incidents.
- The agents add explanations and a proposed action, not a better grade. Their own was right on 49 of 60 incidents, v3's on 52; at organisations no model had seen, on 77 of 125, v3's on 67 and v4's on 82. So a case keeps the model's grade.
<!-- headline:end -->

All numbers come from committed result files; the [detailed results](docs/results.md) include the baselines, the next model
and how to reproduce them.

## How it works
1. **Grade.** A LightGBM model scores the incident and names its main reasons (SHAP).
2. **Route.** A threshold chosen on validation data closes clear noise without any LLM call.
3. **Investigate.** Three agents (LangGraph) gather evidence, reach a verdict and propose an action. The evidence
   they cite must exist in the case; otherwise it goes to a person.
4. **Approve.** Containing an account or a device needs one approver, or two when it would affect many others. One approval
   settles every case that waits for the same action. For 7 days it also settles new ones that involve no other device or
   account, if the model is at least 99% sure of an attack (for uploaded alerts only a person's grade counts). One person can
   undo it in all of them. A person also gets the real attacks that none of the actions fits, and what looks harmless although
   the model is not sure or the most similar earlier incident was a real attack. Actions are simulated and logged: TidySOC is
   not connected to any real system.
5. **Check.** People check 2% of the cases that closed without them: half at random, half where the model was least sure. If
   one was a real attack, the agents look for an action, and closed cases that share an alert with it or are most like it come
   back to a person.
6. **Learn.** People's corrections become training labels. A new model first runs in shadow next to the current one, and only
   an admin can promote it, after four checks. Whoever uploads their own alerts, as a CSV file or an export from Microsoft
   Defender, grades a few of them or sends the grades their team gave before. The model uses those for that organisation only,
   without a new training run. From 20 grades on, the upload page shows how far the model can be trusted there.

The data is [Microsoft GUIDE](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction): real,
anonymised incidents graded by security analysts (CDLA-Permissive-2.0). The idea follows Microsoft's
[Copilot for Security Guided Response](https://arxiv.org/abs/2407.09017).

## Run it yourself
With Docker: the web app, the API, Postgres and nightly backups.
```
cp .env.example .env        # fill in the two secrets it asks for
docker compose up -d --build
```
Then open http://localhost:7860 and sign in with a token from
`docker compose exec app python -m triagecrew.api.token_cli --sub alice --role approver`. Add `--profile monitoring` for Prometheus and Grafana. The GUIDE data is not included, and
without it the app opens but triages nothing: [docs/results.md](docs/results.md#reproduce) shows how to get it with your own
Kaggle account.

For development (Python 3.12, Windows PowerShell):
```powershell
py -3.12 -m venv .venv; .venv\Scripts\pip install -e .[dev]
.venv\Scripts\python -m pytest
cd web; npm ci; npm run build; cd ..                                         # the web app (Node 24)
$env:TRIAGECREW_JWT_KEY = "any secret of 32 or more characters"
.venv\Scripts\python -m triagecrew.serve                                    # http://localhost:7860, API under /api
.venv\Scripts\python -m triagecrew.replay --limit 200 --speed 2             # feed it test incidents
.venv\Scripts\python -m triagecrew.api.token_cli --sub alice --role approver   # a token to sign in with
```

## Where to look
| Topic | Place |
|---|---|
| Agents, approvals, guardrails | `src/triagecrew/crew/`, `src/triagecrew/agents/`, `src/triagecrew/guardrails/` |
| How the agents are tested | `scripts/eval_agents.py`, [its results](docs/results.md#agent-crew-and-guardrails) |
| Web app (React, TypeScript) | `web/` |
| Model, features, router | `src/triagecrew/model/`, `src/triagecrew/features/`, `src/triagecrew/router/` |
| The model and its limits | [docs/model-card.md](docs/model-card.md) |
| The data and its traps | [docs/data-card.md](docs/data-card.md) |
| Security: threats, defences, open gaps | [docs/security.md](docs/security.md) |
| Why it is built this way | [docs/decisions.md](docs/decisions.md) |
| Deploying it (free hosting or your own server) | [deploy/README.md](deploy/README.md) |
| Kubernetes and Terraform, run in CI on a throwaway cluster | `deploy/helm/`, `deploy/terraform/` |
| Monitoring and alerts | [deploy/monitoring/README.md](deploy/monitoring/README.md), one runbook per alert in `docs/runbooks/` |

## Licence
The code is under the [MIT licence](LICENSE); inside it the project goes by its first name, `triagecrew`. The data and the models it uses keep their own licences: see the
[data card](docs/data-card.md).
