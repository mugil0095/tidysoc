# Model card: incident grading model

**What it does.** It reads one security incident and returns the probability of three grades: real attack (TruePositive),
real but harmless activity (BenignPositive), and false alarm (FalsePositive). A router then closes the incident or passes it
to the agents.

**Type.** LightGBM with calibrated (isotonic) probabilities. Inputs are 120 numbers per incident: counts of alert categories,
entity types, verdicts and MITRE ATT&CK techniques, the duration, and how the organisation's and the main detector's past
incidents were graded. For an organisation that uploads its own alerts, that history is what its own people graded,
in the app or before.

**Versions.** v3 (`models/v3`) has been in production on the live demo since December 2026. It replaced v1 (`models/phase1`), which a
fresh install starts with and an admin can roll back to. A candidate first runs in shadow: it scores the same incidents and
decides nothing.

## Use
- **Meant for:** a first sorting of incidents in GUIDE's format, from organisations it was trained on,
  in a demo, with people checking. Other organisations have to grade some of their own incidents first.
- **Not meant for:** closing alerts in a real security team without new training and a new threshold on that team's data;
  judging people; any use where nobody checks the closed cases.

## Results
<!-- card:start -->
| On the GUIDE test split | v1 | v3 |
|---|---|---|
| Trained on (incidents) | 150,014 | 601,041 |
| Validation incidents | 26,474 | 106,067 |
| Test incidents | 303,220 | 303,220 |
| Macro-F1 | **0.909** | **0.921** |
| Real attacks: precision / recall | 0.904 / 0.844 | 0.910 / 0.869 |
| Benign positives: precision / recall | 0.929 / 0.955 | 0.943 / 0.958 |
| False positives: precision / recall | 0.911 / 0.910 | 0.921 / 0.925 |
| Real attacks graded as harmless | 15.6% | 13.1% |
| Incidents closed automatically | 51.0% | 61.8% |
| Real attacks closed automatically | 0.78% | 0.90% |

**Organisations it knows, and organisations it has never seen** (v1, the same test split; `python -m scripts.new_orgs`):

| | In its training data | New |
|---|---|---|
| Organisations | 3,215 | 1,185 |
| Incidents | 301,213 | 2,007 |
| Macro-F1 | **0.910** | **0.573** |
| Real attacks graded as harmless | 15.4% | 58.5% |
| Incidents closed automatically | 51.3% | 4.4% |
| Real attacks closed automatically | 0.77% of 62,227 | 1.60% of 313 |

**A new customer, before and after it grades some of its own incidents** (v3's recipe, trained without a fifth of GUIDE's organisations; measured on 20,681 later incidents of the 285 of them that have enough; `python -m scripts.new_customer`):

| Own incidents graded | 0 | 5 | 20 | 50 |
|---|---|---|---|---|
| Macro-F1 | **0.322** | **0.777** | **0.833** | **0.839** |
| Real attacks graded as harmless | 79.8% | 36.4% | 27.1% | 21.7% |
| Real attacks the threshold alone would close | 0.69% of 4,063 | 1.72% of 4,063 | 1.65% of 4,063 | 2.09% of 4,063 |

It starts lower than in the table above. Most new organisations there have one or two incidents, from detectors the model knows. Here the detectors are new to it as well, as they are in the app. The incidents to grade were picked at random. With harmless ones alone it would miss 96.0% of the real attacks after 5 grades and 97.7% after 20, so the app does the picking, and it warns whoever sends a file in which only harmless ones are graded. The threshold would go over its 1% limit, so for uploads the app does not use it.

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
  many real attacks there. So the agents look at every uploaded incident that people have not graded, and the model closes none
  by itself.
- **It does worse on some stretches of traffic** than on the test split as a whole, and then closes more real attacks than the
  1% limit: see the replay table in [results.md](results.md#next-model-and-drift).
- **The 1% limit is an average.** Inside single organisations the model can close far more of the real attacks, and on later
  days it scores lower than on the test split: see the stress tests in [results.md](results.md#next-model-and-drift).
- **The explanations (SHAP) describe the model before calibration,** so they show direction and rank, not exact probabilities.
- **The data covers a few weeks of 2024.** Attacks change; the Model page shows how far recent incidents have drifted from the
  training data.

## Changing it
People's corrections become labels, and a retrained model ships as a candidate. An admin can promote it only when four
checks pass, and can roll back: [runbook](runbooks/model-promotion.md).
