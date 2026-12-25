"""Microsoft Defender's incidents as rows in GUIDE's columns. GUIDE was made from such incidents, so nearly every column has
its counterpart in what Microsoft Graph returns for /security/incidents?$expand=alerts (or /security/alerts_v2):
https://learn.microsoft.com/graph/api/resources/security-alertevidence
"""

from collections.abc import Iterator

from triagecrew.data.columns import BP, FP, TP

GRADES = {"truePositive": TP, "informationalExpectedActivity": BP, "falsePositive": FP}
_ACCOUNT = {"AccountName": "userAccount.accountName", "AccountSid": "userAccount.userSid",
            "AccountUpn": "userAccount.userPrincipalName", "AccountObjectId": "userAccount.azureAdUserId"}
# kind of evidence: GUIDE's EntityType, and where its columns come from (the first of several that is filled)
EVIDENCE = {
    "user": ("User", _ACCOUNT),
    "mailbox": ("Mailbox", _ACCOUNT | {"AccountUpn": "userAccount.userPrincipalName upn primaryAddress"}),
    "device": ("Machine", {"DeviceId": "mdeDeviceId azureAdDeviceId", "DeviceName": "deviceDnsName hostName"}),
    "ip": ("Ip", {"IpAddress": "ipAddress", "CountryCode": "countryLetterCode"}),
    "url": ("Url", {"Url": "url"}),
    "file": ("File", {"FileName": "fileDetails.fileName", "FolderPath": "fileDetails.filePath",
                      "Sha256": "fileDetails.sha256"}),
    "process": ("Process", {"FileName": "imageFile.fileName", "FolderPath": "imageFile.filePath",
                            "Sha256": "imageFile.sha256"}),
    "analyzedMessage": ("MailMessage", {"NetworkMessageId": "networkMessageId", "AccountUpn": "recipientEmailAddress"}),
    "mailCluster": ("MailCluster", {"EmailClusterId": "clusterByValue"}),
    "cloudApplication": ("CloudApplication", {"ApplicationId": "appId", "ApplicationName": "displayName"}),
    "oauthApplication": ("OAuthApplication", {"OAuthApplicationId": "appId"}),
    "registryKey": ("RegistryKey", {"RegistryKey": "registryKey"}),
    "registryValue": ("RegistryValue", {"RegistryKey": "registryKey", "RegistryValueName": "registryValueName",
                                        "RegistryValueData": "registryValue"}),
    "azureResource": ("AzureResource", {"ResourceIdName": "resourceName resourceId", "ResourceType": "resourceType"}),
}  # any other kind keeps its name, and has no columns of its own in GUIDE
# Defender's API does not return these two columns, but in GUIDE they follow from the others (99% of the rows)
IMPACTED = {"User", "Machine", "Mailbox", "CloudApplication", "AzureResource"}
MAIL = {"MailMessage", "Mailbox", "MailCluster"}


def _name(value) -> str | None:
    """GUIDE's spelling of Defender's values: noThreatsFound -> NoThreatsFound."""
    return None if value in (None, "", "unknown", "unknownFutureValue") else str(value)[:1].upper() + str(value)[1:]


def _find(evidence: dict, places: str):
    for place in places.split():
        value = evidence
        for name in place.split("."):
            value = (value or {}).get(name)
        if value not in (None, ""):
            return str(value)
    return None


def rows(data) -> Iterator[dict]:
    """One row per piece of evidence, as in GUIDE. `data`: what the API returned, or a list of the incidents in it.
    Anything else raises AttributeError, KeyError or TypeError."""
    for item in data if isinstance(data, list) else data.get("value", [data]):
        for alert in item.get("alerts", [item]):  # alerts_v2 returns alerts without their incidents
            category = alert.get("category") or next(iter(alert.get("categories") or []), None)
            shared = {
                "IncidentId": alert["incidentId"], "AlertId": alert["id"], "Timestamp": alert["createdDateTime"],
                "DetectorId": alert.get("detectorId") or alert["title"], "AlertTitle": alert["title"], "Category": category,
                "MitreTechniques": ";".join(alert.get("mitreTechniques") or []) or None,
                "ThreatFamily": alert.get("threatFamilyName"),
                "IncidentGrade": GRADES.get(item.get("classification"), GRADES.get(alert.get("classification"))),
            }
            # cut, as these are repeated on every row: else a small file could fill the memory
            shared = {column: None if value is None else str(value)[:1000] for column, value in shared.items()}
            for e in alert.get("evidence") or [{"@odata.type": "genericEntityEvidence"}]:  # no alert gets lost
                kind = e["@odata.type"].rpartition(".")[2].removesuffix("Evidence")
                entity, columns = EVIDENCE.get(kind, (_name(kind), {}))
                verdict = _name(e.get("verdict"))
                suspicious = verdict == "Suspicious" and entity not in MAIL or \
                    verdict == "Malicious" and entity in ("File", "Process")
                impacted = entity in IMPACTED or category == "Exfiltration" and entity in ("MailMessage", "File")
                yield shared | {column: _find(e, places) for column, places in columns.items()} | {
                    "EntityType": entity, "EvidenceRole": "Impacted" if impacted else "Related",
                    "Roles": _name(next(iter(e.get("roles") or []), None)), "LastVerdict": verdict,
                    "SuspicionLevel": "Suspicious" if suspicious else None,
                    "AntispamDirection": _name(e.get("antiSpamDirection")),
                }
