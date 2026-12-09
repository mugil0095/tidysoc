import polars as pl

from triagecrew.data.columns import GUIDE_COLUMNS
from triagecrew.data.convert import csv_to_parquet, sample_incidents


def _rows(incidents: dict[int, int]) -> list[dict]:
    rows, i = [], 0
    for inc, n in incidents.items():
        for _ in range(n):
            rows.append({"Id": i, "OrgId": 1, "IncidentId": inc, "AlertId": i,
                         "IncidentGrade": "TruePositive", "Timestamp": "2024-06-04T06:05:15.000Z"})
            i += 1
    return rows


def test_csv_to_parquet_roundtrip(make_evidence, tmp_path):
    csv = tmp_path / "x.csv"
    make_evidence(_rows({1: 3, 2: 3, 3: 2})).write_csv(csv)
    out = tmp_path / "x.parquet"
    assert csv_to_parquet(csv, out) == 8
    df = pl.read_parquet(out)
    assert df.height == 8
    assert df.columns == GUIDE_COLUMNS


def test_sample_keeps_whole_incidents(make_evidence, tmp_path):
    pq = tmp_path / "x.parquet"
    make_evidence(_rows({i: 5 for i in range(40)})).write_parquet(pq)
    out = tmp_path / "s.parquet"
    kept = sample_incidents(pq, out, fraction=0.5)
    sizes = pl.read_parquet(out).group_by("IncidentId").len()["len"].to_list()
    assert 0 < kept < 40
    assert set(sizes) == {5}  # no incident is split
    assert sample_incidents(pq, tmp_path / "all.parquet", fraction=1.0) == 40
