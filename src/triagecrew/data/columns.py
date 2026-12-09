"""GUIDE column contract.

Header order of GUIDE_Train.csv as downloaded on 2026-12-09 (same 45 names as the paper's
Table 4). GUIDE_Test.csv has one extra column, `Usage` (Public/Private).
"""

GUIDE_COLUMNS: list[str] = [
    "Id", "OrgId", "IncidentId", "AlertId", "Timestamp", "DetectorId", "AlertTitle", "Category",
    "MitreTechniques", "IncidentGrade", "ActionGrouped", "ActionGranular", "EntityType",
    "EvidenceRole", "DeviceId", "Sha256", "IpAddress", "Url", "AccountSid", "AccountUpn",
    "AccountObjectId", "AccountName", "DeviceName", "NetworkMessageId", "EmailClusterId",
    "RegistryKey", "RegistryValueName", "RegistryValueData", "ApplicationId", "ApplicationName",
    "OAuthApplicationId", "ThreatFamily", "FileName", "FolderPath", "ResourceIdName",
    "ResourceType", "Roles", "OSFamily", "OSVersion", "AntispamDirection", "SuspicionLevel",
    "LastVerdict", "CountryCode", "State", "City",
]  # fmt: skip

TP, BP, FP = "TruePositive", "BenignPositive", "FalsePositive"
LABELS: tuple[str, str, str] = (TP, BP, FP)

LEAKAGE_COLUMNS = ("ActionGrouped", "ActionGranular")
ID_COLUMNS = ("Id", "OrgId", "IncidentId", "AlertId")
INCIDENT_KEY = ["OrgId", "IncidentId"]
TS_FORMAT = "%Y-%m-%dT%H:%M:%S%.fZ"  # e.g. 2024-06-04T06:05:15.000Z

# GUIDE has no nulls in entity columns: one placeholder ID per column means "missing".
# Each is the column's most frequent value, 63-100% of rows in both train and test (checked
# 2026-12-09, docs/data-notes.md). Compare as strings: synthetic test data uses strings.
MISSING_IDS: dict[str, str] = {
    "DeviceId": "98799", "AccountUpn": "673934", "AccountSid": "441377",
    "AccountObjectId": "425863", "AccountName": "453297", "DeviceName": "153085",
    "IpAddress": "360606", "Url": "160396", "Sha256": "138268", "FileName": "289573",
    "CountryCode": "242", "State": "1445", "City": "10630", "ApplicationId": "2251",
    "FolderPath": "117668", "RegistryKey": "1631", "OAuthApplicationId": "881",
    "NetworkMessageId": "529644", "ResourceIdName": "3586",
}  # fmt: skip
ACCOUNT_COLS = ("AccountUpn", "AccountSid", "AccountObjectId", "AccountName")
DEVICE_COLS = ("DeviceId", "DeviceName")
ENTITY_COLS = (*ACCOUNT_COLS, *DEVICE_COLS, "IpAddress", "Url", "Sha256", "FileName")
