import polars as pl

from triagecrew.crew.store import CaseStore
from triagecrew.replay import replay


def test_replay_enqueues_in_first_alert_order_once(tmp_path):
    path = tmp_path / "live.parquet"
    pl.DataFrame({"OrgId": [1, 1, 2, 1], "IncidentId": [5, 6, 7, 5],
                  "Timestamp": ["2024-06-03", "2024-06-01", "2024-06-02", "2024-06-04"]}).write_parquet(path)
    cases = CaseStore(tmp_path / "c.db")
    assert replay(cases, path, speed=0, limit=2) == 2
    assert [j["case_key"] for j in cases.jobs()] == ["1:6", "2:7"]
    assert replay(cases, path, speed=0) == 3  # already-queued incidents are not duplicated
    assert [j["case_key"] for j in cases.jobs()] == ["1:6", "2:7", "1:5"]


def test_a_restarted_replay_goes_straight_to_what_is_new(tmp_path, monkeypatch):
    path, waits = tmp_path / "live.parquet", []
    pl.DataFrame({"OrgId": [1, 2, 3], "IncidentId": [6, 7, 8], "Timestamp": ["1", "2", "3"]}).write_parquet(path)
    cases = CaseStore(tmp_path / "c.db")
    monkeypatch.setattr("triagecrew.replay.time.sleep", waits.append)
    replay(cases, path, speed=0.05, limit=2)
    assert waits == [20, 20]
    replay(cases, path, speed=0.05, limit=3)
    assert waits == [20, 20, 20] and len(cases.jobs()) == 3
