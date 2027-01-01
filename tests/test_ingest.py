from pathlib import Path

import polars as pl
import pytest

from triagecrew.crew.store import LEARN_AT
from triagecrew.data.columns import GUIDE_COLUMNS, MISSING_IDS
from triagecrew.ingest import SCHEMA, STRING_COLS, TEMPLATE, grades_in, parse_upload, typed_ids, typed_names

GOOD = (b"IncidentId,AlertId,Timestamp,DetectorId,Category,EntityType,EvidenceRole,AccountUpn,IncidentGrade\n"
        b"5,1,2024-06-04T06:05:15.000Z,7,InitialAccess,User,Impacted,alice@corp.com,TruePositive\n"
        b"5,2,2024-06-04T06:06:15.000Z,7,InitialAccess,Ip,Related,,\n")


def test_upload_becomes_guide_rows_for_the_uploaders_org():
    df = parse_upload(GOOD, org_id=1_000_001)
    assert df.columns == GUIDE_COLUMNS and df.height == 2
    assert df["OrgId"].to_list() == [1_000_001, 1_000_001]
    assert df["IncidentGrade"].null_count() == 2  # the agents read the evidence: a grade must not be in it
    upn = df["AccountUpn"].to_list()
    assert upn[0] > 10**12 and upn[0] == parse_upload(GOOD, org_id=1_000_001)["AccountUpn"][0]  # stable pseudonym
    assert upn[1] == int(MISSING_IDS["AccountUpn"])  # empty -> GUIDE's "missing" placeholder
    assert df["DeviceId"].to_list() == [int(MISSING_IDS["DeviceId"])] * 2  # absent column -> placeholder


def test_schema_matches_the_evidence_file():
    assert dict(parse_upload(GOOD, org_id=1_000_001).schema) == SCHEMA
    live = Path("data/processed/evidence_live.parquet")
    if not live.exists():
        pytest.skip("GUIDE evidence not present (CI)")
    assert dict(pl.read_parquet_schema(live)) == SCHEMA


@pytest.mark.parametrize("body, msg", [
    (b"IncidentId,AlertId\n1,2\n", "missing columns"),
    (GOOD.replace(b"2024-06-04T06:05:15.000Z", b"yesterday"), "Timestamp"),
    (GOOD.split(b"\n")[0] + b"\n", "no rows"),
    (GOOD.replace(b"\n5,2,", b"\n ,2,"), "IncidentId"),
    (GOOD.replace(b"TruePositive", b"tp"), "IncidentGrade"),
    (b"\x80 not csv", "CSV"),
    (b'\n"a\n",' + b"a," * 500_000 + b"b\n1\n", "at most 1000 columns"),  # polars needs seconds for these
])
def test_bad_uploads_are_refused_with_a_reason(body, msg):
    with pytest.raises(ValueError, match=msg):
        parse_upload(body, org_id=1)


def test_the_uploader_gets_back_which_number_is_which_incident():
    body = GOOD.replace(b"\n5,1,", b"\n INC-7 ,1,")
    typed = typed_ids(body)
    assert typed["5"] == "5" and set(typed.values()) == {"5", "INC-7"}
    assert set(typed) == {str(i) for i in parse_upload(body, org_id=1)["IncidentId"]}


def test_every_number_that_stands_for_a_text_comes_back_with_it():
    text = {c: f" x-{c} " for c in GUIDE_COLUMNS} | {"Timestamp": "2024-06-04T06:05:15.000Z", "IncidentGrade": ""}
    body = "\n".join(map(",".join, (text, text.values()))).encode()
    [stored], names = parse_upload(body, org_id=1).to_dicts(), typed_names(body)
    for c in set(GUIDE_COLUMNS) - STRING_COLS - {"Id", "OrgId"}:  # these two are the app's own
        assert names[f"{stored[c]:.0f}"] == ("x-DeviceName" if c == "DeviceId" else f"x-{c}"), c
    assert not {f"x-{c}" for c in STRING_COLS} & set(names.values())


def test_numbers_and_empty_cells_need_no_name():
    assert set(typed_names(GOOD).values()) == {"alice@corp.com"}
    assert typed_names(GOOD.replace(b"AccountUpn", b"EmailClusterId").replace(b"alice@corp.com", b"inf")) == {}


def test_the_names_need_no_device_name_and_ignore_columns_that_the_app_does_not_read():
    assert set(typed_names(GOOD.replace(b"AccountUpn", b"DeviceId")).values()) == {"alice@corp.com"}
    assert typed_names(GOOD.replace(b"AccountUpn", b"Comment")) == {}


def test_a_name_that_only_looks_like_a_number_does_not_block_the_file():
    body = GOOD.replace(b"alice@corp.com", "12\u00b2".encode())  # 12 squared: isdigit() says yes, int() fails
    assert typed_names(body) == {str(parse_upload(body, org_id=1)["AccountUpn"][0]): "12\u00b2"}


def test_a_device_goes_by_its_name_where_any_row_has_one():
    row = "5,1,2024-06-04T06:05:15.000Z,7,Ransomware,Machine,Impacted,"
    body = "\n".join(["IncidentId,AlertId,Timestamp,DetectorId,Category,EntityType,EvidenceRole,DeviceId,DeviceName",
                      row + "id-1,laptop-14", row + "id-1,", row + "id-2,", row + "id-2,server-02", row + "id-3,"]).encode()
    names = typed_names(body)
    assert [names[str(n)] for n in parse_upload(body, org_id=1)["DeviceId"]] == [
        "laptop-14", "laptop-14", "server-02", "server-02", "id-3"]


def test_an_incident_with_a_grade_on_every_row_is_graded():
    assert grades_in(GOOD) == grades_in(TEMPLATE.encode()) == {}
    whole = GOOD.replace(b"Related,,", b"Related,,FalsePositive")
    assert grades_in(whole) == {"5": "TruePositive"}  # one real attack in it is enough
    assert grades_in(whole.replace(b"True", b"Benign")) == {"5": "BenignPositive"}


def test_a_quoted_empty_cell_is_empty():  # PowerShell's Export-Csv writes them so
    quoted = GOOD.replace(b"Related,,", b'Related,"",""')
    assert parse_upload(quoted, org_id=1).equals(parse_upload(GOOD, org_id=1)) and grades_in(quoted) == {}


def test_row_limit():
    rows = GOOD.split(b"\n")
    with pytest.raises(ValueError, match="at most 2"):
        parse_upload(rows[0] + b"\n" + b"\n".join([rows[1]] * 3) + b"\n", org_id=1, max_rows=2)


def test_the_example_file_is_valid_and_big_enough_to_teach_the_model_with():
    assert parse_upload(TEMPLATE.encode(), org_id=9)["IncidentId"].n_unique() > LEARN_AT[0]


def test_a_row_uploaded_again_is_not_counted_twice(tmp_path, monkeypatch):
    from triagecrew.crew.store import CaseStore
    from triagecrew.ingest import save

    monkeypatch.chdir(tmp_path)
    store = CaseStore(str(tmp_path / "c.db"))
    alice, bob = store.tenant_org("alice"), store.tenant_org("bob")
    head, *rows = TEMPLATE.splitlines()
    head, rows = f"{head},EmailClusterId", [f"{r},NaN" for r in rows]  # NaN: an empty number, as some tools write it
    new = rows[0].replace("INC-1001", "INC-2001")
    later = "\n".join([head, new, new, *rows])  # the next export: the old rows in other places, and two equal new ones
    first = "\n".join([head, *rows])
    for org, file in ((alice, first), (alice, later), (alice, later), (bob, first)):
        for f in (tmp_path / "data" / "uploads").glob("*.parquet"):
            f.unlink()  # just restarted: uploads are open before the earlier files are back on the disk
        keys, _ = save(store, parse_upload(file.encode(), org), org, "x")
        assert len(keys) == len({r.split(",")[0] for r in file.splitlines()[1:]})  # every incident of the file is answered
    stored = pl.concat([pl.read_parquet(u["data"]) for u in store.uploads()])
    assert dict(stored.group_by("OrgId").len().iter_rows()) == {alice: len(rows) + 2, bob: len(rows)}


def test_only_known_incidents_with_new_alerts_are_checked_again(tmp_path, monkeypatch):
    from triagecrew.crew.store import NEW_ALERTS, CaseStore
    from triagecrew.ingest import save

    monkeypatch.chdir(tmp_path)
    store = CaseStore(str(tmp_path / "c.db"))
    org = store.tenant_org("alice")
    head, *rows = TEMPLATE.splitlines()
    save(store, parse_upload(TEMPLATE.encode(), org), org, "alice")
    store._x("UPDATE jobs SET status = 'done'")
    new = rows[0].replace(",User,", ",Ip,")  # as the first row of its file, with the first one's alert and time
    later = "\n".join([head, new, *rows, rows[0].replace("INC-1001", "INC-2001")]).encode()
    save(store, parse_upload(later, org), org, "alice")
    names = typed_ids(later)
    assert {names[j["case_key"].split(":")[1]]: j["reason"] for j in store.jobs("queued")} == {
        "INC-1001": NEW_ALERTS, "INC-2001": None}
    ids = [i for u in store.uploads(org) for i in pl.read_parquet(u["data"])["Id"]]
    assert len(ids) == len(set(ids)) == len(rows) + 2  # the agents cite evidence by them


def test_grades_in_a_file_are_there_before_its_incidents_and_count_for_earlier_ones(tmp_path, monkeypatch):
    from triagecrew.crew.store import OWN_GRADES, CaseStore
    from triagecrew.ingest import save

    monkeypatch.chdir(tmp_path)
    store = CaseStore(":memory:")
    org, queue, graded = store.tenant_org("alice"), store.enqueue_all, []
    store.enqueue((str(org), "99"), "upload:alice")
    store.finish_job(store.claim_job("w")["job_id"], "done")
    store.create(f"{org}:99", str(org), "99", "closed_no_action")
    monkeypatch.setattr(store, "enqueue_all", lambda *args, **kw: graded.append(store.own_grades(org)) or queue(*args, **kw))
    head, row, _ = GOOD.split(b"\n", 2)
    body = b"\n".join([head, *(b"%d%s" % (i, row[1:]) for i in range(LEARN_AT[0]))])
    save(store, parse_upload(body, org), org, "alice", "uploader", grades_in(body))
    assert len(graded) == 1 and len(graded[0]) == LEARN_AT[0]  # else the worker could give them to the agents
    assert {j["case_key"]: j["reason"] for j in store.jobs("queued")}[f"{org}:99"] == OWN_GRADES


def test_a_large_file_takes_no_more_statements_than_a_small_one(tmp_path, monkeypatch):
    from triagecrew.crew.store import ACTIVITY, CaseStore
    from triagecrew.ingest import save

    monkeypatch.chdir(tmp_path)

    def statements(incidents):  # each takes 20 ms on the live app, which answers nobody meanwhile
        store = CaseStore(":memory:")
        org, (head, row, _) = store.tenant_org("alice"), GOOD.split(b"\n", 2)
        body = b"\n".join([head, *(b"%d%s" % (i, row[1:]) for i in range(incidents)), b"999,9" + row[3:].replace(b"True", b"False")])
        before = ACTIVITY.uses
        save(store, parse_upload(body, org), org, "alice", "uploader", grades_in(body))
        assert len(store.jobs("queued")) == len(store.own_grades(org)) == incidents + 1
        return ACTIVITY.uses - before
    assert statements(40) == statements(LEARN_AT[-1])  # both reach the last step, which takes one more


def test_restore_rewrites_upload_files_after_a_restart(tmp_path, monkeypatch):
    from triagecrew.crew.store import CaseStore
    from triagecrew.ingest import restore, save

    monkeypatch.chdir(tmp_path)
    store = CaseStore(str(tmp_path / "c.db"))
    org = store.tenant_org("alice")
    keys, _ = save(store, parse_upload(GOOD, org), org, "alice")
    assert keys == [(str(org), "5")] and [j["case_key"] for j in store.jobs()] == [f"{org}:5"]
    for f in (tmp_path / "data" / "uploads").glob("*.parquet"):
        f.unlink()  # a restarted Space starts with an empty disk
    assert restore(store) == 1
    files = sorted(p.name for p in (tmp_path / "data" / "uploads").glob("*.parquet"))
    assert "_empty.parquet" in files and len(files) == 2
