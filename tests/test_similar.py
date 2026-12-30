import polars as pl
import pytest

from tests.test_tools import _row
from triagecrew.agents.tools import EvidenceStore
from triagecrew.similar import alike, similar_attacks

BP = "BenignPositive"
ONE = {"AccountUpn": "A"}
TWO = ONE | {"DeviceId": "D1"}


def found(make_evidence, *earlier, me=TWO, minute=60):
    """The attack the rule names for incident 20, which starts at `minute`. `earlier`: (incident, minute, values, grade)."""
    graded = [_row(inc, inc * 10, i, at, IncidentGrade=grade) | values for i, (inc, at, values, grade) in enumerate(earlier)]
    mine = [_row(20, 200, 99, minute) | me, _row(20, 201, 100, minute + 50) | me]
    got = similar_attacks(alike(make_evidence(mine).lazy(), make_evidence(graded).lazy())).collect()
    return got.select("IncidentId_other", "shared").rows()


ATTACK = "TruePositive"


@pytest.mark.parametrize("earlier, attack", [
    ([(1, 0, TWO, ATTACK)], [("1", 2)]),
    ([(1, 0, ONE, ATTACK)], []),  # one shared value can be a server that everybody uses
    ([(1, 0, TWO | {"IpAddress": "I1"}, ATTACK), (2, 5, TWO, BP)], []),  # equally close: the latest counts
    ([(1, 5, TWO, ATTACK), (2, 0, TWO, BP)], [("1", 2)]),
    ([(1, 0, TWO, ATTACK), (2, 5, ONE, BP)], [("1", 2)]),  # a closer one counts, not a later one
    ([(1, 90, TWO, ATTACK)], []),  # began after it
    ([(1, 60, TWO, ATTACK)], []),  # began at the same moment
    ([(1, 0, ONE, ATTACK), (1, 90, TWO, ATTACK)], []),  # what came after it does not count
    ([(1, 0, TWO, None), (2, 0, ONE, BP)], []),
    ([(1, 5, TWO, None), (2, 0, TWO, ATTACK)], [("2", 2)]),  # nobody has graded the first
    ([(1, 0, TWO | {"OrgId": 2}, ATTACK), (1, 0, {}, ATTACK)], []),  # another organisation's numbers mean something else
    ([(1, 0, {}, ATTACK)], []),  # GUIDE's numbers for "missing" are no accounts or devices
])
def test_the_most_similar_earlier_incident_decides(make_evidence, earlier, attack):
    assert found(make_evidence, *earlier) == attack


def test_it_is_the_incident_that_the_agents_find_too(make_evidence, tmp_path):
    names = [{"AccountUpn": f"A{i % 7}", "DeviceId": f"D{i % 5}", "IpAddress": f"I{i % 11}"} for i in range(60)]
    past = make_evidence([_row(i, i, i, i, IncidentGrade=ATTACK if i % 3 else BP) | n for i, n in enumerate(names)])
    now = make_evidence([_row(100 + i, i, i, 70) | {k: v for k, v in n.items() if i % 4 or k == "IpAddress"}
                         for i, n in enumerate(reversed(names))])
    past.write_parquet(tmp_path / "past.parquet")
    now.write_parquet(tmp_path / "now.parquet")
    store, theirs = EvidenceStore(tmp_path / "now.parquet", tmp_path / "past.parquet"), {}
    for i in range(100, 160):
        [first, *_] = store.similar_incidents(("1", str(i))).facts["incidents"]
        if first["grade"] == ATTACK and first["shared_entities"] >= 2:
            theirs[str(i)] = (first["incident_id"], first["shared_entities"])
    ours = similar_attacks(alike(now.lazy(), past.lazy())).collect()  # many incidents at once: how the script measures it
    assert theirs and theirs == {i: (o, n) for i, o, n in ours.select("IncidentId", "IncidentId_other", "shared").iter_rows()}


@pytest.fixture
def like(evidence):
    """_like_attacks() on rows of (incident, minute, values)."""
    from triagecrew.crew.cli import _like_attacks

    def ask(*files, incidents=("2", "3"), attacks=("1",), org="1"):
        evidence(*([_row(inc, inc * 10, i, at) | values for i, (inc, at, values) in enumerate(rows)] for rows in files))
        return _like_attacks(org, list(incidents), list(attacks))
    return ask


THREE = TWO | {"IpAddress": "I1"}
OTHER_ORG = {"OrgId": 2}
DAY = 24 * 60


@pytest.mark.parametrize("live, history, attack", [
    ([(1, 0, TWO), (2, 9, TWO)], [], "1:1"),
    ([(1, 0, ONE), (2, 9, TWO)], [], None),  # one shared value can be a server that everybody uses
    ([(1, 9, TWO), (2, 0, TWO)], [], None),  # it came before the attack
    ([(1, 0, TWO), (4, 5, TWO), (2, 9, TWO)], [], None),  # another incident is as close, and later: nobody has found that to be one
    ([(1, 0, TWO), (2, 9, TWO)], [(4, 5, TWO)], None),  # the same with one that people graded long ago
    ([(1, 0, THREE), (4, 5, TWO), (2, 9, THREE)], [(5, 6, TWO)], "1:1"),  # the attack is closer
    ([(1, 0, TWO), (4, 5, TWO | OTHER_ORG), (2, 9, TWO)], [(4, 5, TWO | OTHER_ORG)], "1:1"),
    ([(1, 0, TWO | OTHER_ORG), (2, 9, TWO)], [], None),
    ([(1, 0, TWO | OTHER_ORG), (2, 9, TWO | OTHER_ORG), (2, 9, TWO)], [], None),  # the other organisation's incident 2 is like one
    ([(1, 0, TWO), (2, DAY, TWO)], [], "1:1"),
    ([(1, 0, TWO), (2, DAY + 1, TWO)], [], None),  # so long after an attack, what is like it hardly ever is one too
    ([(1, 0, TWO), (1, 9, ONE), (2, DAY + 9, TWO)], [], "1:1"),  # a day after the last thing that both share
    ([(1, 0, TWO), (1, 9, {"IpAddress": "I1"}), (2, DAY + 9, TWO)], [], None),
])
def test_an_incident_is_like_a_found_attack_if_no_other_earlier_one_is_closer(like, live, history, attack):
    assert like(live, history) == ({"1:2": {"attack": attack, "shared": 3 if THREE in live[0] else 2, "case": True}} if attack else {})


def test_each_attack_that_people_find_leads_to_the_next_one_like_it(like):
    row = [(1, 0, TWO), (2, 5, TWO), (3, 9, TWO)]
    assert list(like(row)) == ["1:2"] and list(like(row, incidents=["3"], attacks=["2"])) == ["1:3"]
    assert {case: hit["attack"] for case, hit in like(row, attacks=["1", "2"]).items()} == {"1:2": "1:1", "1:3": "1:2"}
    assert like(row, incidents=[]) == like(row, attacks=[]) == like(row, attacks=["7"]) == {}


def test_uploaded_incidents_are_compared_with_what_was_sent_before(like):
    own = {"OrgId": 1_000_000}
    rows = [(1, 0, TWO | own), (2, 9, TWO | own)]
    assert list(like([], [], rows, org="1000000")) == ["1000000:2"]


def test_a_grade_counts_some_hours_after_its_incident_began(make_evidence, monkeypatch):
    from scripts import similar_attacks as script

    monkeypatch.setattr(script, "AT_ONCE", 1)  # one after the other, also across organisations
    past = make_evidence([_row(1, 10, 1, 0) | TWO, _row(2, 20, 2, 300, IncidentGrade=BP) | TWO, _row(1, 10, 3, 0) | TWO | {"OrgId": 2}])
    now = make_evidence([_row(20, 200, 4, 420) | TWO, _row(21, 210, 5, 180) | TWO, _row(20, 200, 6, 1) | TWO | OTHER_ORG,
                         _row(22, 220, 7, DAY + 1) | TWO | OTHER_ORG])
    asked = script.hits(now.lazy(), past.lazy(), hours=(0, 4))  # 2 began two hours before 20: too soon to be graded
    assert sorted(asked.select("OrgId", "IncidentId", "hours", "IncidentId_other", "soon").rows()) == [
        ("1", "20", 4, "1", True), ("1", "21", 0, "1", True), ("2", "20", 0, "1", True), ("2", "22", 0, "1", False), ("2", "22", 4, "1", False)]


def test_the_script_counts_what_the_rule_adds_to_the_model():
    from scripts.similar_attacks import report

    cases = pl.DataFrame({"OrgId": [1, 1, 1, 1, 2, 2], "IncidentId": [1, 2, 3, 4, 1, 2], "attack": [True, True, False, True, True, True],
                          "pred": [BP, BP, BP, ATTACK, BP, BP], "in_use": [True, False, False, False, False, True]})
    asked = cases.filter(~((pl.col("OrgId") == 2) & (pl.col("IncidentId") == 2))).select("OrgId", "IncidentId", hours=pl.lit(8))
    assert report(cases, asked) == {
        "without_a_person": {"cases": 5, "attacks": 4, "by_model": 2, "attacks_by_model": 2},
        "asked": {"8": {"cases": 4, "attacks": 3, "by_model": 1, "attacks_by_model": 1,  # the model finds 1:4 itself
                        "without_the_organisation_with_most": {"cases": 1, "attacks": 1, "by_model": 0, "attacks_by_model": 0,
                                                               "attacks_missed": 2}}}}
