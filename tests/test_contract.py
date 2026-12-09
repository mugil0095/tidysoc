import pandera.errors
import pytest

from triagecrew.data.contract import check_evidence, validate_evidence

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


def _lazy(make_evidence, **kw):
    return make_evidence([ROW | {"IncidentGrade": "TruePositive"} | kw]).lazy()


def test_check_passes_valid_batch(make_evidence):
    assert check_evidence(_lazy(make_evidence))["rows"] == 1


@pytest.mark.parametrize(
    "bad",
    [{"IncidentGrade": "Maybe"}, {"Timestamp": "not a time"}, {"Timestamp": "2999-01-01T00:00:00.000Z"}],
)
def test_check_rejects_bad_batch(make_evidence, bad):
    with pytest.raises(ValueError):
        check_evidence(_lazy(make_evidence, **bad))
