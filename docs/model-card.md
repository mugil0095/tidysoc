# Model card: incident grading model

**What it does.** It reads one security incident and returns the probability of three grades: real attack (TruePositive),
real but harmless activity (BenignPositive), and false alarm (FalsePositive). A router then closes the incident or passes it
to the agents. The chance of a real attack counts twice more: from 30% on a person is asked even if another grade is likelier, and
from 99% on an action that somebody approved in the last 7 days is taken here too, without asking again
([decisions](decisions.md), numbers 11 and 14).

**Type.** LightGBM with calibrated (isotonic) probabilities. Inputs are 122 numbers per incident (v1: 120): counts of alert categories,
entity types, verdicts and MITRE ATT&CK techniques, the duration, and how the organisation's and the main detector's past
incidents were graded. For an organisation that uploads its own alerts, that history is what its own people graded,
in the app or before.

**Versions.** v4 (`models/v4`) has been in production on the live demo since late December 2026. It has v3's data and settings, plus light
copies of the training incidents that look as if a new customer had sent them. It replaced v3 (`models/v3`), which an admin can go back
to. A fresh install starts with v1 (`models/phase1`). A new model first runs in shadow: it scores the same incidents and decides nothing.

## Use
- **Meant for:** a first sorting of incidents in GUIDE's format, from organisations it was trained on,
  in a demo, with people checking. Other organisations have to grade some of their own incidents first.
- **Not meant for:** closing alerts in a real security team without new training and a new threshold on that team's data;
  judging people; any use where nobody checks the closed cases.

## Results
<!-- card:start -->
| On the GUIDE test split | v1 | v4 |
|---|---|---|
| Trained on (incidents) | 150,014 | 601,041 |
| Validation incidents | 26,474 | 106,067 |
| Test incidents | 303,220 | 303,220 |
| Macro-F1 | **0.909** | **0.922** |
| Real attacks: precision / recall | 0.904 / 0.844 | 0.916 / 0.867 |
| Benign positives: precision / recall | 0.929 / 0.955 | 0.941 / 0.961 |
| False positives: precision / recall | 0.911 / 0.910 | 0.923 / 0.925 |
| Real attacks graded as harmless | 15.6% | 13.3% |
| Incidents closed automatically | 50.6% | 61.1% |
| Real attacks closed automatically | 0.71% | 0.81% |

**Organisations it knows, and organisations it has never seen** (v4, the same test split; `python -m scripts.new_orgs`):

| | In its training data | New |
|---|---|---|
| Organisations | 3,953 | 447 |
| Incidents | 302,663 | 557 |
| Macro-F1 | **0.922** | **0.621** |
| Real attacks graded as harmless | 13.2% | 54.4% |
| Incidents closed automatically | 61.2% | 2.9% |
| Real attacks closed automatically | 0.81% of 62,461 | 1.27% of 79 |

**A new customer, before and after it grades some of its own incidents** (the recipe of v3 and v4, trained without a fifth of GUIDE's organisations; measured on 20,681 later incidents of the 285 of them that have enough; `python -m scripts.new_customer`):

| Own incidents graded | 0 | 5 | 20 | 50 |
|---|---|---|---|---|
| Macro-F1, v3 | **0.322** | **0.777** | **0.833** | **0.839** |
| Macro-F1, v4 | **0.509** | **0.822** | **0.844** | **0.854** |
| Real attacks graded as harmless, v3 | 79.8% | 36.4% | 27.1% | 21.7% |
| Real attacks graded as harmless, v4 | 63.9% | 25.1% | 21.7% | 18.8% |
| Real attacks graded as harmless without a question to a person, v3 | 69.0% | 19.6% | 14.3% | 10.7% |
| Real attacks graded as harmless without a question to a person, v4 | 51.5% | 15.6% | 11.3% | 10.3% |
| Real attacks the threshold alone would close, v3 | 0.69% of 4,063 | 1.72% of 4,063 | 1.65% of 4,063 | 2.09% of 4,063 |
| Real attacks the threshold alone would close, v4 | 0.22% of 4,063 | 1.55% of 4,063 | 1.99% of 4,063 | 2.31% of 4,063 |

It starts lower than in the table above. Most new organisations there have one or two incidents, from detectors the model knows. Here the detectors are new to it as well, as they are in the app. The incidents to grade were picked at random. With harmless ones alone it would miss nearly all real attacks after 5 and 20 grades (v3: 96.0% and 97.7%; v4: 91.7% and 91.6%), so the app does the picking, and it warns whoever sends a file in which only harmless ones are graded. The threshold would go over its 1% limit, so for uploads the app does not use it.

A person is asked about an incident that looks harmless if the model still gives an attack a chance of 30% or more, or if the most similar one that the customer has graded was an attack. Before the first grade that is 7.0% of the incidents, and 34.9% of them are attacks; after 20 grades that is 5.8% of the incidents, and 35.0% of them are attacks (v4).

**How far that customer can trust it.** From 20 grades on, the upload page compares the model with the team: it grades each graded incident as if only the others were known. What such a result was worth on the later incidents of the same organisations:

| After 20 graded incidents (in brackets: organisations) | v3 | v4 |
|---|---|---|
| Same grade as the team for at least 95%: later incidents graded right | 93.9% (145) | 93.7% (163) |
| Same grade as the team for 80% to 95%: later incidents graded right | 81.8% (78) | 79.9% (72) |
| Same grade as the team for 60% to 80%: later incidents graded right | 67.9% (48) | 68.7% (34) |
| Same grade as the team for less than 60%: later incidents graded right | 66.2% (14) | 63.4% (16) |
| Found at least 80% of the attacks: later attacks found | 95.4% (60) | 95.8% (68) |
| Found 50% to 80% of the attacks: later attacks found | 58.1% (15) | 85.0% (14) |
| Found less than 50% of the attacks: later attacks found | 25.0% (37) | 33.7% (30) |
| Fewer than 3 attacks among them: later attacks found | 1.4% (173) | 7.6% (173) |

The comparison is a little too optimistic: on average v4 gave 89.1% of these incidents the team's grade, and 85.6% of the later ones. And agreeing says little about attacks. Where fewer than 3 of the graded incidents were attacks, v4 still graded 89.8% of the later ones right, but it found only 7.6% of the attacks among them. So the page counts attacks apart, and says when there were too few to tell.

**Microsoft Defender's own format** carries what the model needs: 20,000 test incidents written in it and read back by the importer got the same grade in 100.00% of the cases (v3; macro-F1 0.926 before, 0.926 after; `python -m scripts.defender_format`). The importer follows Microsoft's documentation; an export from a real Defender tenant has not been tried.
<!-- card:end -->

Baselines, the confidence bound on the router and the run on early traffic are in [results.md](results.md). Training data and
its limits are in the [data card](data-card.md).

## How it was chosen
- 15% of the training incidents are held out for validation. The settings, the calibration and the router's threshold were all
  chosen on that same 15%, so validation numbers are slightly optimistic. The test split was used only to report.
- The threshold is set so that at most 1% of real attacks are closed, with 95% confidence (Clopper-Pearson bound).
- After-the-fact labels (what analysts did about an alert) are never inputs.

## Known weaknesses
- **It leans on the organisation's history, and a new organisation has none.** The second table above shows the effect: for new
  organisations it misses most real attacks, though it closes few incidents by itself. Alerts uploaded to the demo always come
  from a new organisation. Its people grade a few of them, and the model learns from that (third table), but it still misses
  many real attacks there. The agents look at every uploaded incident that people have not graded, and the model closes none by
  itself, but this rarely saves an attack that it missed ([numbers](results.md#agent-crew-and-guardrails)). So a new customer
  should grade about 20 incidents first.
- **It does worse on some stretches of traffic** than on the test split as a whole, and then closes more real attacks than the
  1% limit: see the replay table in [results.md](results.md#next-model-and-drift).
- **The 1% limit is an average.** Inside single organisations the model can close far more of the real attacks. On days later than
  its training data it scores lower and goes over the limit, so in real use the threshold has to be chosen again on recent incidents
  that people graded: see the stress tests in [results.md](results.md#next-model-and-drift).
- **The explanations (SHAP) describe the model before calibration,** so they show direction and rank, not exact probabilities.
- **The data covers a few weeks of 2024.** Attacks change; the Model page shows how far recent incidents have drifted from the
  training data.

## Changing it
People's corrections become labels, and a retrained model ships as a candidate. An admin can promote it only when four
checks pass, and can roll back: [runbook](runbooks/model-promotion.md).
