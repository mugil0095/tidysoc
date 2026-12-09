
from triagecrew.data.columns import TP
from triagecrew.features.incident import build_incident_features, fit_vocabs


def _row(inc, alert, **kw):
    base = {"Id": f"{inc}-{alert}", "OrgId": 1, "IncidentId": inc, "AlertId": alert,
            "DetectorId": 10, "Timestamp": "2024-06-04T06:00:00.000Z", "IncidentGrade": TP,
            "EntityType": "User", "Category": "InitialAccess"}
    return base | kw


def _build(make_evidence, rows):
    ev = make_evidence(rows).lazy()
    return build_incident_features(ev, fit_vocabs(ev))


def test_one_row_per_incident(make_evidence):
    rows = [_row(i, a) for i in (1, 2, 3) for a in (1, 2, 3)]
    feats, _ = _build(make_evidence, rows)
    assert feats.height == 3


def test_counts(make_evidence):
    rows = [
        _row(1, 1, EntityType="User", Timestamp="2024-06-04T06:00:00.000Z"),
        _row(1, 1, EntityType="Ip"),
        _row(1, 2, EntityType="User"),
        _row(1, 3, EntityType="User", DetectorId=11),
        _row(1, 3, EntityType="Ip", Timestamp="2024-06-04T06:30:00.000Z"),
    ]
    f = _build(make_evidence, rows)[0].row(0, named=True)
    assert (f["n_alerts"], f["n_evidence"], f["n_entity_types"], f["n_detectors"]) == (3, 5, 2, 2)
    assert f["duration_min"] == 30.0
    assert f["top_detector"] == "10"


def test_mitre_multi_hot(make_evidence):
    rows = [_row(1, 1, MitreTechniques="T1078;T1110"), _row(2, 1, MitreTechniques=None),
            _row(3, 1, MitreTechniques="")]
    ev = make_evidence(rows).lazy()
    feats, _ = build_incident_features(ev, fit_vocabs(ev) | {"mitre": ["T1078", "T1110"]})
    feats = feats.sort("IncidentId")
    assert feats.row(0, named=True)["mitre_T1078"] == 1
    assert feats.row(0, named=True)["mitre_T1110"] == 1
    assert feats["mitre_T1078"][1:].to_list() == [0, 0]  # null and empty -> zeros


def test_no_leakage(make_evidence):
    rows = [_row(1, 1, ActionGrouped="ContainAccount", ActionGranular="x")]
    feats, _ = _build(make_evidence, rows)
    assert not [c for c in feats.columns if "Action" in c]


def test_null_grade_counted(make_evidence):
    feats, report = _build(make_evidence, [_row(1, 1, IncidentGrade=None), _row(2, 1)])
    assert feats.sort("IncidentId")["label"].to_list() == [None, TP]
    assert report["null_grade"] == 1


def test_inconsistent_grade_uses_mode(make_evidence):
    rows = [_row(1, 1), _row(1, 2), _row(1, 3, IncidentGrade="FalsePositive")]
    feats, report = _build(make_evidence, rows)
    assert feats["label"].to_list() == [TP]
    assert report["inconsistent_grade"] == 1
    assert report["incidents"] == 1


def test_output_sorted_by_incident_key(make_evidence):
    # group_by returns rows in arbitrary order; downstream splits are positional, so sort
    ids = [37, 5, 91, 12, 64, 3, 78, 25, 50, 8, 99, 41, 17, 70, 2, 55, 33, 86, 21, 60]
    feats, _ = _build(make_evidence, [_row(i, 1) for i in ids])
    keys = feats.select("OrgId", "IncidentId")
    assert keys.equals(keys.sort("OrgId", "IncidentId"))
