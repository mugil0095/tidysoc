from triagecrew.data.columns import GUIDE_COLUMNS, LABELS, LEAKAGE_COLUMNS


def test_columns_contract():
    assert "IncidentGrade" in GUIDE_COLUMNS
    assert set(LEAKAGE_COLUMNS) <= set(GUIDE_COLUMNS)
    assert len(LABELS) == 3 and len(set(LABELS)) == 3
