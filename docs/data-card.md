# Data card: Microsoft GUIDE

**Source.** [GUIDE on Kaggle](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction), described in
[arXiv 2407.09017](https://arxiv.org/abs/2407.09017). Licence: **CDLA-Permissive-2.0**, as stated in the dataset's description.
The raw data is not in this repository; DVC files record the version used.

**What it is.** Real security incidents from Microsoft customers, graded by security analysts. From the paper: 13M evidence rows,
1.6M alerts, 1M incidents, 6.1k organisations, 9.1k detectors, collected over two weeks. In the files, 98% of the rows are dated
21 May to 16 June 2024, with a few as early as November 2023.

**Unit.** One evidence row is one entity (an account, a device, an IP address) in one alert. This project grades whole
incidents: `OrgId` plus `IncidentId`.

## What was found in the files
| | Train | Test |
|---|---|---|
| Evidence rows | 9,516,837 | 4,147,992 |
| Incidents | 730,778 | 303,220 |
| Incidents without a grade | 23,670 (dropped) | 0 |

- No training incident has rows that disagree about the grade.
- The split is GUIDE's own and covers the same weeks in both parts. 4,054 of the 4,400 test organisations are also in the training
  file, so the overall test score mostly describes known organisations. The [model card](model-card.md#results) shows new ones
  separately.
- Incident sizes vary a lot: one test incident has 10,004 rows. The agents therefore see a summary and at most 30 rows: the first ones, and in uploaded incidents, which can grow, the first and the last ones.

## Privacy
Names, addresses and other sensitive values were hashed and replaced by random numbers by the publisher, and timestamps carry
noise. Nothing in this project tries to reverse that. Categories and MITRE ATT&CK technique ids are readable.

## Traps to know about
- **Missing values are hidden.** Each entity column has one placeholder number that means "missing", and it is the most common
  value (device: 96% of rows, IP address: 78%, account: 64%). `MISSING_IDS` in `src/triagecrew/data/columns.py` lists them.
- **Some columns give the answer away.** `ActionGrouped` and `ActionGranular` record what analysts did afterwards. They are
  never model inputs; the crew evaluation uses them only to check proposed actions.
- **`Usage`** exists only in the test file (a Kaggle leaderboard split) and is ignored.

## Limits
- The grades are analysts' judgements, not proven truth.
- There is no free text, so GUIDE contains no prompt injections. The red-team set (`evals/redteam/`) is synthetic.
- A few weeks of one vendor's customers do not represent every security team.

## Other data used
- **MITRE ATT&CK** (enterprise, from `github.com/mitre/cti`), for looking up techniques. (c) The MITRE Corporation, used under
  its terms of use.
- **Uploads by users** of the live demo: see [security.md](security.md#uploaded-data).
