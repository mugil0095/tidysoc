import json
from datetime import datetime, timedelta

import pytest

from triagecrew.agents.tools import EvidenceStore

T0 = "2024-06-04T06:00:00.000Z"


def _ts(minute):
    return f"{datetime(2024, 6, 4, 6) + timedelta(minutes=minute):%Y-%m-%dT%H:%M:00.000Z}"


def _row(inc, alert, rid, minute, **kw):
    base = {"Id": rid, "OrgId": 1, "IncidentId": inc, "AlertId": alert, "Timestamp": _ts(minute),
            "IncidentGrade": "TruePositive", "Category": "InitialAccess", "DetectorId": 7,
            "DeviceId": "98799", "IpAddress": "360606", "AccountUpn": "673934", "CountryCode": "242"}
    return base | kw


@pytest.fixture
def store(make_evidence, tmp_path):
    history = [
        # incident 10, 60 minutes before: account A on device D1 from country 5
        _row(10, 100, 1, 0, AccountUpn="A", EntityType="User"),
        _row(10, 100, 2, 0, DeviceId="D1", EntityType="Machine"),
        _row(10, 100, 3, 0, CountryCode="5", AccountUpn="A", EntityType="Ip", IpAddress="I1"),
        # incident 11, shares account A, graded BenignPositive
        _row(11, 110, 4, 30, AccountUpn="A", IncidentGrade="BenignPositive"),
        # incident 12, much later: must never count as history for incident 20
        _row(12, 120, 5, 200, AccountUpn="A", DeviceId="D9"),
    ]
    live = [
        # incident 20 at minute 60: account A on new device D2, new IP I2, from country 8
        _row(20, 200, 6, 60, AccountUpn="A", EntityType="User", ActionGrouped="ContainAccount"),
        _row(20, 200, 7, 60, DeviceId="D2", EntityType="Machine"),
        _row(20, 200, 8, 61, AccountUpn="A", IpAddress="I2", CountryCode="8", EntityType="Ip",
             MitreTechniques="T1078"),
    ]
    hist_p, live_p = tmp_path / "history.parquet", tmp_path / "live.parquet"
    make_evidence(history).write_parquet(hist_p)
    make_evidence(live).write_parquet(live_p)
    attack = tmp_path / "attack.json"
    attack.write_text(json.dumps({"objects": [{
        "type": "attack-pattern", "name": "Valid Accounts", "description": "Adversaries may use "
        "credentials of existing accounts.", "kill_chain_phases": [{"phase_name": "initial-access"}],
        "external_references": [{"source_name": "mitre-attack", "external_id": "T1078"}]}]}))
    return EvidenceStore(live_p, history_path=hist_p, attack_path=attack)


KEY = ("1", "20")


def test_incident_items_have_stable_ids_and_no_leakage(store):
    a, b = store.incident_items(KEY), store.incident_items(KEY)
    assert [i.evidence_id for i in a] == [i.evidence_id for i in b]
    assert [i.evidence_id for i in a] == ["ev:1:20:summary", "ev:1:20:6", "ev:1:20:7", "ev:1:20:8"]
    for item in a:
        assert not {"IncidentGrade", "ActionGrouped", "ActionGranular"} & set(item.facts)
        assert "98799" not in map(str, item.facts.values())  # placeholder IDs are dropped


def test_entity_history_uses_only_earlier_rows(store):
    h = store.entity_history(KEY, "AccountUpn", "A")
    assert h.evidence_id == "hist:AccountUpn:A"
    assert h.facts["prior_incidents"] == 2  # 10 and 11; 12 is later
    assert h.facts["minutes_since_last_seen"] == 30.0  # last seen at minute 30 (incident 11)
    assert h.facts["is_new_device"] is True  # D2 never seen with A before (D1 was)
    assert h.facts["is_new_ip"] is True
    assert h.facts["country_id_changed"] is True  # 5 before, 8 now


def test_nothing_is_new_without_something_to_compare_with(make_evidence, tmp_path):
    rows = [_row(30, 300, 1, 0, AccountUpn="B", EntityType="User"), _row(30, 300, 2, 0, DeviceId="D7", EntityType="Machine"),
            _row(30, 300, 3, 0, AccountUpn="B", IpAddress="I9", CountryCode="8", EntityType="Ip")]
    make_evidence(rows).write_parquet(tmp_path / "live.parquet")
    facts = EvidenceStore(tmp_path / "live.parquet").entity_history(("1", "30"), "AccountUpn", "B").facts
    assert facts["prior_incidents"] == 0
    assert (facts["is_new_ip"], facts["is_new_device"], facts["country_id_changed"]) == (None, None, None)


def test_placeholder_ids_are_not_entities(store):
    h = store.entity_history(KEY, "DeviceId", "98799")
    assert h.facts == {"missing_value": True}


def test_similar_incidents_are_earlier_and_exclude_self(store):
    s = store.similar_incidents(KEY, k=3)
    ids = [x["incident_id"] for x in s.facts["incidents"]]
    assert ids and set(ids) <= {"10", "11"} and "20" not in ids and "12" not in ids
    assert all(x["shared_entities"] == 1 for x in s.facts["incidents"])  # only account A
    assert {x["grade"] for x in s.facts["incidents"]} <= {"TruePositive", "BenignPositive"}


def test_attack_technique_lookup(store):
    t = store.attack_technique("T1078")
    assert t.evidence_id == "attck:T1078" and t.facts["name"] == "Valid Accounts"
    assert t.facts["tactics"] == ["initial-access"]
    assert store.attack_technique("T9999").facts == {"found": False}


def test_blast_radius_counts_devices_that_have_only_a_name(make_evidence, tmp_path):
    rows = [_row(40, 400 + i, i, i, AccountUpn="A", DeviceName=f"N{i}", DeviceId="D1" if i < 2 else "98799")
            for i in range(6)]
    make_evidence(rows).write_parquet(tmp_path / "live.parquet")
    store = EvidenceStore(tmp_path / "live.parquet")
    assert store.blast_radius(("1", "40"), "AccountUpn", "A")["distinct_devices"] == 6


def test_blast_radius_ignores_placeholders(store):
    assert store.blast_radius(KEY, "AccountUpn", "A")["distinct_devices"] == 3  # D1, D2, D9


def test_index_gives_same_answers_and_is_sorted(make_evidence, tmp_path, store):
    import polars as pl

    from triagecrew.agents.tools import CORE_COLUMNS, build_index

    live_idx, hist_idx = build_index(tmp_path / "live.parquet", tmp_path / "history.parquet", tmp_path / "idx")
    h = pl.read_parquet(hist_idx)
    assert h.columns == CORE_COLUMNS
    assert h["OrgId"].to_list() == sorted(h["OrgId"].to_list())
    fast = EvidenceStore(live_idx, history_path=hist_idx)
    for fn, args in ((fast.entity_history, ("AccountUpn", "A")), (fast.similar_incidents, ()),
                     (fast.blast_radius, ("AccountUpn", "A"))):
        assert fn(KEY, *args) == getattr(store, fn.__name__)(KEY, *args)
    assert [i.facts for i in fast.incident_items(KEY)] == [i.facts for i in store.incident_items(KEY)]


def test_large_incident_is_capped_with_a_summary(make_evidence, tmp_path):
    rows = [_row(30, 300 + i % 7, 1000 + i, i, EntityType=["User", "Ip", "Machine"][i % 3],
                 MitreTechniques="T1078;T1110" if i == 0 else None) for i in range(80)]
    path = tmp_path / "big.parquet"
    make_evidence(rows).write_parquet(path)
    items = EvidenceStore(path).incident_items(("1", "30"), max_rows=12)
    assert len(items) == 13 and items[0].evidence_id == "ev:1:30:summary"
    s = items[0].facts
    assert (s["evidence_rows"], s["alerts"], s["rows_shown"]) == (80, 7, 12)
    assert s["entity_types"] == {"Ip": 27, "Machine": 26, "User": 27}
    assert s["mitre_techniques"] == ["T1078", "T1110"]
    types = [i.facts["EntityType"] for i in items[1:]]
    assert {"User", "Ip", "Machine"} <= set(types)  # rows spread across entity types


def test_the_last_rows_of_a_large_uploaded_incident_are_shown_too(make_evidence, tmp_path):
    path, many = tmp_path / "big.parquet", range(1000, 1040)  # Ids, one a minute
    rows = [_row(30, 300, i, i - 1000, OrgId=org, EntityType="User") for org in (1, 1000001) for i in many]
    make_evidence(rows).write_parquet(path)

    def shown(org):
        return [int(i.facts["Id"]) for i in EvidenceStore(path).incident_items((org, "30"), max_rows=10)[1:]]
    assert shown("1000001") == [*many[:5], *many[-5:]]  # a later file may have brought those
    assert shown("1") == [*many[:10]]  # as in the published evaluation of the agents


def test_uploaded_alerts_are_seen_without_a_restart(make_evidence, tmp_path):
    live, up = tmp_path / "live.parquet", tmp_path / "uploads"
    up.mkdir()
    make_evidence([{"OrgId": 1, "IncidentId": 1, "AlertId": 1, "Timestamp": "2024-06-04T06:05:15.000Z"}]).write_parquet(live)
    make_evidence([]).write_parquet(up / "_empty.parquet")
    store = EvidenceStore(live, uploads=up / "*.parquet")
    make_evidence([{"Id": 77, "OrgId": 1000001, "IncidentId": 5, "AlertId": 9, "Timestamp": "2024-06-04T06:05:15.000Z",
                    "Category": "InitialAccess"}]).write_parquet(up / "a.parquet")
    items = store.incident_items(("1000001", "5"))
    assert items and "InitialAccess" in str([i.facts for i in items])
