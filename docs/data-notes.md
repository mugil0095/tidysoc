# GUIDE data notes

Facts about the dataset, filled from the paper now and checked against the real files after download.

## From the paper (arXiv 2407.09017)
- Kaggle: `Microsoft/microsoft-security-incident-prediction`; `GUIDE_train.csv` and `GUIDE_test.csv`, 70/30 split stratified by grade, OrgId and DetectorId.
- 13M evidence rows, 33 entity types, 1.6M alerts, 1M incidents, two weeks, 6.1k orgs, 9.1k detectors, 441 MITRE ATT&CK techniques.
- Labels: `IncidentGrade` (TruePositive / BenignPositive / FalsePositive); ~26k alerts with remediation labels (`ActionGrouped`, `ActionGranular`).
- Anonymised: sensitive values SHA1-hashed, then replaced by random IDs; timestamps carry noise.
- Recommended metric: macro-F1 with precision and recall.
- Licence: **CDLA-Permissive-2.0**, confirmed in the Kaggle dataset description (Kaggle's licence field just says "other").

## Checked on the real files (downloaded 2026-12-09 with the Kaggle CLI 2.2.5)
- Files: `GUIDE_Train.csv` (2,425,409,087 bytes), `GUIDE_Test.csv` (1,087,963,831 bytes), plus `GUIDE_Test_Queue_Rankings.csv` (136,325 bytes; prioritisation labels from the 2026 follow-up paper, not used in Phase 1).
- Header: train has the paper's 45 columns (order differs from the paper's table; `src/triagecrew/data/columns.py` follows the file). Test has one extra column, `Usage` (Public 2,915,437 rows / Private 1,232,555 rows; a Kaggle leaderboard split, ignored).
- Train: 9,516,837 rows, 730,778 incidents (OrgId, IncidentId).
- `IncidentGrade` values are exactly `TruePositive`, `BenignPositive`, `FalsePositive`. Row counts in train: BenignPositive 4,110,817; TruePositive 3,322,713; FalsePositive 2,031,967; null 51,340.
- Incidents with no grade: 23,670 in the full train file; incidents whose rows disagree on the grade: 0. Both counted with a one-off Polars query on 2026-12-09 (not a committed script). `results/phase1/data_report.json` counts the same things for the file the pipeline was run on (the 5% sample: 1,165 ungraded).
- `Category` holds readable MITRE tactic names (e.g. InitialAccess, Exfiltration, CommandAndControl).
- `MitreTechniques` holds readable technique IDs separated by `;` (e.g. `T1078;T1078.004`), often null.
- `Timestamp` format: `2024-06-04T06:05:15.000Z`.
- `AlertTitle`, `DeviceName`, `FileName`, `CountryCode`, `State`, `City` etc. are integer IDs (anonymised), as the paper says.

## Placeholder IDs (checked 2026-12-09, Phase 2)
- Entity columns have no nulls. One placeholder ID per column means "missing": it is the most frequent value, 63-100% of rows in both train and test (e.g. DeviceId 98799 = 96%, IpAddress 360606 = 78%, AccountUpn 673934 = 64%, CountryCode 242 = 92%). Listed in `MISSING_IDS` (`src/triagecrew/data/columns.py`); the evidence tools drop them.
- Incident sizes are long-tailed: one real test incident has 10,004 evidence rows across 2,867 alerts, so the tools return a summary plus at most 30 rows spread across entity types.

## MITRE ATT&CK (downloaded 2026-12-09)
- `data/attack/enterprise-attack.json` from github.com/mitre/cti (master), 49,257,997 bytes, sha256 starts `f92e8ec8b0e6f56f`; 706 active (not revoked or deprecated) techniques. Used only by the `attack_technique` lookup tool. ATT&CK is (c) The MITRE Corporation, used under its terms of use.

## Injection classifiers (downloaded 2026-12-09, run on the GTX 1650 with torch 2.11.0+cu128)
- `Horizon-Labs/prompt-injection-guard-base` rev `ada120c45c` (default; Apache-2.0, not gated), labels SAFE / INJECTION.
- `patronus-studio/wolf-defender-prompt-injection` rev `ec5dd02af5` (Apache-2.0, not gated), labels BENIGN / INJECTION.
- `protectai/deberta-v3-base-prompt-injection-v2` rev `90c9989b1a` (Apache-2.0; archived by its authors), labels SAFE / INJECTION.
- Meta Llama Prompt Guard 2 not used: gated behind a licence form with personal details.
