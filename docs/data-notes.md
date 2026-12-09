# GUIDE data notes

Facts about the dataset, filled from the paper now and checked against the real files after download.

## From the paper (arXiv 2407.09017)
- Kaggle: `Microsoft/microsoft-security-incident-prediction`; `GUIDE_train.csv` and `GUIDE_test.csv`, 70/30 split stratified by grade, OrgId and DetectorId.
- 13M evidence rows, 33 entity types, 1.6M alerts, 1M incidents, two weeks, 6.1k orgs, 9.1k detectors, 441 MITRE ATT&CK techniques.
- Labels: `IncidentGrade` (TruePositive / BenignPositive / FalsePositive); ~26k alerts with remediation labels (`ActionGrouped`, `ActionGranular`).
- Anonymised: sensitive values SHA1-hashed, then replaced by random IDs; timestamps carry noise.
- Recommended metric: macro-F1 with precision and recall.
- Licence: described as CDLA-2.0 in the papers. **Not yet confirmed on the Kaggle page.**

## To check after download (Task 1, step 4)
- [ ] Licence shown on the Kaggle page
- [ ] Exact header of train and test (test may have extra columns)
- [ ] `IncidentGrade` exact values and null count
- [ ] Whether `Category` and `MitreTechniques` hold readable values; `MitreTechniques` separator
- [ ] `Timestamp` format
