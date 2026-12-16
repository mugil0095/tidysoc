import polars as pl

from scripts.export_labels import export
from triagecrew.crew.store import CaseStore


def test_export_writes_the_latest_label_per_case(tmp_path):
    s = CaseStore(tmp_path / "c.db")
    s.add_label("7:8", "TruePositive", "carol", "analyst", "correction")
    s.add_label("7:8", "FalsePositive", "carol", "analyst", "correction")
    s.add_label("9:10", "BenignPositive", "dan", "admin", "spot_check")
    out = tmp_path / "labels.parquet"
    assert export(s, out) == 2
    df = pl.read_parquet(out).sort("IncidentId")
    assert df["OrgId"].to_list() == [7, 9] and df["IncidentId"].to_list() == [8, 10]
    assert df["IncidentGrade"].to_list() == ["FalsePositive", "BenignPositive"]
    assert set(df.columns) >= {"labelled_by", "role", "source", "ts"}
