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
