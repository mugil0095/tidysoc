import pandera.errors
import pytest

from triagecrew.data.contract import validate_evidence

ROW = {"Id": 1, "OrgId": 1, "IncidentId": 1, "AlertId": 1, "Timestamp": "2024-06-04T06:05:15.000Z"}


def test_valid_batch_passes(make_evidence):
    df = make_evidence([ROW | {"IncidentGrade": "TruePositive"}, ROW | {"IncidentGrade": None}])
    assert validate_evidence(df).height == 2  # null grade is allowed


def test_unknown_grade_rejected(make_evidence):
    with pytest.raises(pandera.errors.SchemaError):
        validate_evidence(make_evidence([ROW | {"IncidentGrade": "Maybe"}]))


def test_missing_column_rejected(make_evidence):
    df = make_evidence([ROW | {"IncidentGrade": "TruePositive"}]).drop("IncidentId")
    with pytest.raises(pandera.errors.SchemaError):
        validate_evidence(df)
