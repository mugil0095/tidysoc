"""Microsoft Defender's incidents, in the shape Microsoft Graph documents for /security/incidents?$expand=alerts."""

import json
from pathlib import Path

import polars as pl
import pytest

from triagecrew import defender
from triagecrew.crew.store import LEARN_AT
from triagecrew.data.columns import LABELS
from triagecrew.ingest import MAX_ROWS, grades_in, parse_upload, typed_ids


def evidence(kind, verdict="unknown", **values):
    return {"@odata.type": f"#microsoft.graph.security.{kind}Evidence", "createdDateTime": "2026-01-22T12:10:00Z",
            "verdict": verdict, "remediationStatus": "none", "roles": [], "tags": []} | values


def alert(*items, **values):
    return {"id": "da09_1", "incidentId": "29", "status": "new", "classification": None, "detectorId": "da88ec89",
            "title": "Odd sign-in", "category": "InitialAccess", "mitreTechniques": ["T1078", "T1566.002"],
            "threatFamilyName": None, "createdDateTime": "2026-01-22T12:09:22.8566667Z", "evidence": list(items)} | values


def incident(*alerts, **values):
    return {"id": "29", "status": "active", "displayName": "Odd sign-in of alice", "classification": "unknown",
            "alerts": list(alerts)} | values


def file(*incidents):
    return json.dumps({"@odata.context": "https://graph.microsoft.com/v1.0/$metadata#security/incidents",
                       "value": list(incidents)}).encode()


ACCOUNT = {"accountName": "alice", "domainName": "CORP", "userSid": "S-1-5-21", "azureAdUserId": "a-1",
           "userPrincipalName": "alice@corp.com", "displayName": "Alice"}
IMAGE = {"sha1": "aa", "sha256": "bb", "fileName": "powershell.exe", "filePath": "C:\\Windows", "fileSize": 4}
FILE = {"FileName": "powershell.exe", "FolderPath": "C:\\Windows", "Sha256": "bb"}
WHO = {"AccountName": "alice", "AccountSid": "S-1-5-21", "AccountUpn": "alice@corp.com", "AccountObjectId": "a-1"}
ROWS = [  # one of each kind, and GUIDE's columns for it
    (evidence("user", "suspicious", roles=["compromised", "source"], userAccount=ACCOUNT),
     {"EntityType": "User", "EvidenceRole": "Impacted", "Roles": "Compromised", "LastVerdict": "Suspicious",
      "SuspicionLevel": "Suspicious"} | WHO),
    (evidence("mailbox", "malicious", primaryAddress="al@corp.com", upn=None, userAccount=ACCOUNT),
     {"EntityType": "Mailbox", "EvidenceRole": "Impacted", "LastVerdict": "Malicious"} | WHO),
    (evidence("mailbox", primaryAddress="al@corp.com", upn="", userAccount=None),
     {"EntityType": "Mailbox", "EvidenceRole": "Impacted", "AccountUpn": "al@corp.com"}),
    (evidence("device", mdeDeviceId="335b", azureAdDeviceId=None, deviceDnsName="w11.corp.com", hostName="w11"),
     {"EntityType": "Machine", "EvidenceRole": "Impacted", "DeviceId": "335b", "DeviceName": "w11.corp.com"}),
    (evidence("ip", "malicious", ipAddress="203.0.113.9", countryLetterCode="NL", roles=["commandAndControl"]),
     {"EntityType": "Ip", "EvidenceRole": "Related", "IpAddress": "203.0.113.9", "CountryCode": "NL",
      "Roles": "CommandAndControl", "LastVerdict": "Malicious"}),
    (evidence("url", "noThreatsFound", url="https://example.com/a"),
     {"EntityType": "Url", "EvidenceRole": "Related", "Url": "https://example.com/a", "LastVerdict": "NoThreatsFound"}),
    (evidence("file", "malicious", detectionStatus="detected", fileDetails=IMAGE),
     {"EntityType": "File", "EvidenceRole": "Related", "LastVerdict": "Malicious", "SuspicionLevel": "Suspicious"} | FILE),
    (evidence("process", "suspicious", processCommandLine="powershell.exe -enc", imageFile=IMAGE, userAccount=ACCOUNT),
     {"EntityType": "Process", "EvidenceRole": "Related", "LastVerdict": "Suspicious",
      "SuspicionLevel": "Suspicious"} | FILE),
    (evidence("analyzedMessage", "suspicious", networkMessageId="m-1", recipientEmailAddress="alice@corp.com",
              subject="Invoice", antiSpamDirection="inbound"),
     {"EntityType": "MailMessage", "EvidenceRole": "Related", "NetworkMessageId": "m-1", "AccountUpn": "alice@corp.com",
      "AntispamDirection": "Inbound", "LastVerdict": "Suspicious"}),
    (evidence("mailCluster", clusterBy="Subject", clusterByValue="Invoice", emailCount=3),
     {"EntityType": "MailCluster", "EvidenceRole": "Related", "EmailClusterId": "Invoice"}),
    (evidence("cloudApplication", appId=11161, displayName="Office 365"),
     {"EntityType": "CloudApplication", "EvidenceRole": "Impacted", "ApplicationId": "11161",
      "ApplicationName": "Office 365"}),
    (evidence("oauthApplication", appId="app-1", displayName="Reader"),
     {"EntityType": "OAuthApplication", "EvidenceRole": "Related", "OAuthApplicationId": "app-1"}),
    (evidence("registryValue", registryKey="SOFTWARE\\Run", registryValueName="x", registryValue="y.exe"),
     {"EntityType": "RegistryValue", "EvidenceRole": "Related", "RegistryKey": "SOFTWARE\\Run",
      "RegistryValueName": "x", "RegistryValueData": "y.exe"}),
    (evidence("azureResource", resourceId="/subscriptions/1", resourceName="vm-1", resourceType="Virtual Machine"),
     {"EntityType": "AzureResource", "EvidenceRole": "Impacted", "ResourceIdName": "vm-1",
      "ResourceType": "Virtual Machine"}),
    (evidence("cloudLogonRequest", requestId="r-1"), {"EntityType": "CloudLogonRequest", "EvidenceRole": "Related"}),
]


def without_place(df):
    return df.drop("Id")  # tells the row's place in its file


def test_defenders_incidents_give_the_same_rows_as_a_csv_of_them():
    shared = {"IncidentId": "29", "AlertId": "da09_1", "Timestamp": "2026-01-22T12:09:22.8566667Z", "DetectorId": "da88ec89",
              "AlertTitle": "Odd sign-in", "Category": "InitialAccess", "MitreTechniques": "T1078;T1566.002"}
    csv = pl.DataFrame([shared | row for _, row in ROWS], infer_schema_length=None).write_csv().encode()
    ours = parse_upload(file(incident(alert(*(e for e, _ in ROWS)))), org_id=1_000_001)
    assert without_place(ours).to_dicts() == without_place(parse_upload(csv, org_id=1_000_001)).to_dicts()


@pytest.mark.parametrize("body", [
    json.dumps(incident(alert(ROWS[0][0]))).encode(),  # one incident by its id
    json.dumps([incident(alert(ROWS[0][0]))], indent=2).encode("utf-8-sig"),  # several pages put together, by PowerShell
    file(alert(ROWS[0][0])),  # /security/alerts_v2: alerts without their incidents
    file(incident(alert(ROWS[0][0]))).decode().encode("utf-16"),  # what > writes in Windows PowerShell
])
def test_the_other_shapes_that_microsoft_graph_returns(body):
    same = parse_upload(file(incident(alert(ROWS[0][0]))), org_id=1)
    assert without_place(parse_upload(body, org_id=1)).equals(without_place(same)) and typed_ids(body) == {"29": "29"}


def test_the_example_on_the_upload_page_has_enough_grades_to_learn_from():
    body = Path("web/src/defender-example.json").read_bytes()
    grades = grades_in(body)
    assert len(grades) >= LEARN_AT[0] and set(grades.values()) == set(LABELS)
    assert set(grades) < {str(i) for i in parse_upload(body, org_id=1)["IncidentId"]}


def test_the_measuring_script_writes_the_format_that_the_importer_reads():
    from scripts.defender_format import as_defender

    rows = parse_upload(file(incident(*(alert(e, id=f"a{i}") for i, (e, _) in enumerate(ROWS)))), org_id=1).drop("Id")
    assert parse_upload(as_defender(rows.to_dicts()), org_id=1).drop("Id").equals(rows)


def test_no_alert_gets_lost():
    bare = alert(id="b", detectorId=None, category=None, categories=["Malware", "Execution"], mitreTechniques=None, evidence=[])
    df = parse_upload(file(incident(alert(ROWS[0][0]), bare, bare | {"title": "Other"}, bare),
                           incident(id="30", status="redirected")), org_id=1)
    assert df.select("EntityType", "EvidenceRole", "Category", "MitreTechniques").rows()[:2] == [
        ("User", "Impacted", "InitialAccess", "T1078;T1566.002"), ("GenericEntity", "Related", "Malware", None)]
    _, one, other, same = df["DetectorId"]
    assert one == same != other  # no detector: the title stands for it


def test_what_was_taken_away_is_the_target():
    df = parse_upload(file(incident(alert(ROWS[4][0], ROWS[6][0], ROWS[8][0], category="Exfiltration"))), org_id=1)
    assert df.select("EntityType", "EvidenceRole").rows() == [
        ("Ip", "Related"), ("File", "Impacted"), ("MailMessage", "Impacted")]


def test_the_teams_classification_is_their_grade():
    graded = [incident(alert(incidentId=str(i)), id=str(i), classification=c) for i, c in enumerate(
        ["truePositive", "informationalExpectedActivity", "falsePositive", "unknown", None])]
    assert grades_in(file(*graded)) == {"0": "TruePositive", "1": "BenignPositive", "2": "FalsePositive"}
    one, other = alert(classification="falsePositive"), alert(id="b", classification="truePositive")
    for them in (lambda *alerts: file(*alerts), lambda *alerts: file(incident(*alerts))):  # graded alert by alert
        assert grades_in(them(one, other)) == {"29": "TruePositive"} and grades_in(them(one, alert(id="b"))) == {}
    assert grades_in(file(incident(one, other, classification="falsePositive"))) == {"29": "FalsePositive"}


@pytest.mark.parametrize("body", [
    b"{", b'{"value": [', b"[" * 100_000, b"{}", b"[]", b'["a"]', b'{"value": "a"}', b'{"value": [{"id": "29"}]}',
    file(incident(alert(createdDateTime=None))), file(incident(alert(createdDateTime="yesterday"))),
    file(incident(alert(incidentId=None))), file(incident(alert(evidence="a"))), file(incident(alert(evidence=[{}]))),
    file(incident(alert(evidence("user", userAccount="alice")))), file(incident(alert(mitreTechniques=7))),
    file(incident(alert(title="\ud800"))), file(incident(alert(category="\ud800"))),
])
def test_other_json_is_refused_with_a_reason(body):
    with pytest.raises(ValueError):
        parse_upload(body, org_id=1)


def test_a_small_file_cannot_become_huge(monkeypatch):
    read, rows = [], defender.rows
    monkeypatch.setattr(defender, "rows", lambda data: (read.append(1) or row for row in rows(data)))
    many = file(incident(alert(*[{"@odata.type": "x"}] * 50_000, category="x" * 1_000_000)))
    with pytest.raises(ValueError, match="at most 5000 rows"):
        parse_upload(many, org_id=1)
    assert len(read) == MAX_ROWS + 1  # it stops there
    df = parse_upload(file(incident(alert(*[{"@odata.type": "x"}] * 5000, category="x" * 1_000_000))), org_id=1)
    assert df["Category"].str.len_bytes().max() <= 1000  # an alert's text is repeated on each of its rows
