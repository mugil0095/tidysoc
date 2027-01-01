"""Uploaded alerts: a CSV in GUIDE's columns, or Microsoft Defender's incidents as its API returns them (JSON), become
evidence rows for the uploader's own organisation.

GUIDE is anonymised (entity values are integer ids), so uploaded text such as names, IPs or titles is replaced by a
stable pseudonym before anything is stored. The code columns (STRING_COLS, e.g. Category) are kept as typed. Empty or absent entity columns get GUIDE's "missing"
placeholder. IncidentGrade is never stored with the evidence, which the agents read: it counts as the uploader's own grade.
"""

import base64
import csv
import hashlib
import io
import json
import uuid
from itertools import islice
from pathlib import Path

import polars as pl

from triagecrew import defender
from triagecrew.data.columns import GUIDE_COLUMNS, LABELS, MISSING_IDS, TS_FORMAT

STRING_COLS = {"Timestamp", "Category", "MitreTechniques", "IncidentGrade", "ActionGrouped", "ActionGranular",
               "EntityType", "EvidenceRole", "ThreatFamily", "ResourceType", "Roles", "AntispamDirection",
               "SuspicionLevel", "LastVerdict"}
SCHEMA = {c: pl.String if c in STRING_COLS else pl.Float64 if c == "EmailClusterId" else pl.Int64
          for c in GUIDE_COLUMNS}  # the types of data/processed/evidence_live.parquet
REQUIRED = ("IncidentId", "AlertId", "Timestamp", "DetectorId", "Category", "EntityType", "EvidenceRole")
LABEL_COLS = ("IncidentGrade", "ActionGrouped", "ActionGranular")
MAX_ROWS, MAX_COLUMNS, MAX_BYTES = 5000, 1000, 5 * 1024 * 1024  # 50 of Defender's incidents are rarely larger
PSEUDONYM_BASE = 10**12  # above GUIDE's ids, so a pseudonym never collides with a GUIDE id
UPLOADS = Path("data/uploads")

TEMPLATE = (
    "IncidentId,AlertId,Timestamp,DetectorId,Category,EntityType,EvidenceRole,AlertTitle,MitreTechniques,"
    "AccountUpn,DeviceName,IpAddress\n"
    "INC-1001,A-1,2024-06-04T06:05:15.000Z,7,InitialAccess,User,Impacted,Sign-in from new country,T1078,"
    "alice@example.com,,\n"
    "INC-1001,A-2,2024-06-04T06:06:02.000Z,7,InitialAccess,Ip,Related,Sign-in from new country,T1078,,,203.0.113.9\n"
    "INC-1002,A-3,2024-06-04T07:12:40.000Z,7,InitialAccess,User,Impacted,Sign-in from new country,T1078,"
    "bob@example.com,,\n"
    "INC-1003,A-4,2024-06-04T08:30:11.000Z,12,Ransomware,Machine,Impacted,Many files encrypted,T1486,,laptop-14,\n"
    "INC-1004,A-5,2024-06-04T09:01:55.000Z,7,InitialAccess,User,Impacted,Sign-in from new country,T1078,"
    "carol@example.com,,\n"
    "INC-1005,A-6,2024-06-04T09:47:20.000Z,31,Exfiltration,User,Impacted,Large download,T1567,dave@example.com,,\n"
    "INC-1006,A-7,2024-06-04T10:15:03.000Z,12,Ransomware,Machine,Impacted,Many files encrypted,T1486,,server-02,\n"
    "INC-1007,A-8,2024-06-04T11:22:48.000Z,31,Exfiltration,User,Impacted,Large download,T1567,erin@example.com,,\n"
    "INC-1008,A-9,2024-06-04T12:05:36.000Z,7,InitialAccess,User,Impacted,Sign-in from new country,T1078,"
    "frank@example.com,,\n"
)


def _pseudonym(col: str, value: str) -> int:
    # shortcut: unkeyed hash, so guessable values (e.g. a known email) can be confirmed; key it per deployment if
    # uploads ever hold sensitive identifiers
    return PSEUDONYM_BASE + int.from_bytes(hashlib.blake2b(f"{col}\x1f{value}".encode(), digest_size=6).digest(), "big")


def _number(col: str, value: str | None):
    if value is None or value.strip() == "":
        return int(MISSING_IDS[col]) if col in MISSING_IDS else None
    value = value.strip()
    if SCHEMA[col] == pl.Float64:
        try:
            return float(value)
        except ValueError:
            return float(_pseudonym(col, value))
    return int(value) if value.isdecimal() and len(value) < 18 else _pseudonym(col, value)


def _read(body: bytes) -> pl.DataFrame:
    """The file's rows as text, in GUIDE's columns."""
    try:
        text = body.decode(json.detect_encoding(body)).lstrip()  # Windows PowerShell writes UTF-16
        if not text.startswith(("{", "[")):
            if len(next(csv.reader(io.StringIO(text)), ())) > MAX_COLUMNS:
                raise ValueError(f"at most {MAX_COLUMNS} columns per upload")
            return pl.read_csv(io.StringIO(text), infer_schema_length=0, null_values="")
    except (UnicodeDecodeError, csv.Error, pl.exceptions.PolarsError):
        raise ValueError("not a readable CSV file (UTF-8, comma-separated, header row first)") from None
    try:
        return pl.DataFrame(list(islice(defender.rows(json.loads(text)), MAX_ROWS + 1)),
                            schema=dict.fromkeys(GUIDE_COLUMNS, pl.String))
    except (AttributeError, KeyError, RecursionError, TypeError, ValueError):
        raise ValueError("this JSON is not what Microsoft Graph returns for /security/incidents?$expand=alerts") from None


def parse_upload(body: bytes, org_id: int, max_rows: int = MAX_ROWS) -> pl.DataFrame:
    """Validated GUIDE rows (all 45 columns, evidence types) for `org_id`; ValueError says what is wrong."""
    raw = _read(body)
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    if raw.height == 0:
        raise ValueError("the file has no rows")
    if raw.height > max_rows:
        raise ValueError(f"at most {max_rows} rows per upload")
    bad = raw["Timestamp"].str.to_datetime(TS_FORMAT, strict=False).null_count()
    if bad:
        raise ValueError(f"Timestamp must look like 2024-06-04T06:05:15.000Z ({bad} row(s) do not)")
    if raw["IncidentId"].fill_null("").str.strip_chars().eq("").any():
        raise ValueError("every row needs an IncidentId")
    if "IncidentGrade" in raw.columns and not raw["IncidentGrade"].drop_nulls().is_in(LABELS).all():
        raise ValueError(f"IncidentGrade must be {', '.join(LABELS)} or empty")
    data = {}
    for col in GUIDE_COLUMNS:
        values = raw[col].to_list() if col in raw.columns else [None] * raw.height
        if col == "OrgId":
            data[col] = [org_id] * raw.height
        elif col in LABEL_COLS:
            data[col] = [None] * raw.height
        elif col in STRING_COLS:
            data[col] = values
        else:
            data[col] = [_number(col, v) for v in values]
    # from the whole row, as a later file can have another one in the same place, with the same alert and time
    data["Id"] = [_pseudonym("Id", f"{org_id}:{i}:{row}") for i, row in enumerate(raw.rows())]
    return pl.DataFrame(data, schema=SCHEMA)


def typed_ids(body: bytes) -> dict[str, str]:
    """{incident number: the id as typed} of a valid upload, for the uploader's own screen. Never stored here."""
    return {str(_number("IncidentId", v)): v.strip() for v in _read(body)["IncidentId"].unique()}


def typed_names(body: bytes) -> dict[str, str]:
    """{number: the text it stands for} of a valid upload, for the uploader's own screen. Never stored here."""
    raw, names = _read(body), {}
    for col in set(raw.columns) & set(GUIDE_COLUMNS) - STRING_COLS:
        # a device goes by its name: the agents propose its id as often, and no person knows that one
        shown = "DeviceName" if col == "DeviceId" and "DeviceName" in raw.columns else col
        for typed, name in raw.select(col, pl.col(shown).alias("name")).unique(maintain_order=True).iter_rows():
            typed = (typed or "").strip()
            number = _pseudonym(col, typed)
            if _number(col, typed) == number:  # else it was empty, or a number already
                names[str(number)] = (name or "").strip() or names.get(str(number), typed)
    return names


def grades_in(body: bytes) -> dict[str, str]:
    """{incident number: grade} of the incidents in a valid upload that the uploader's people have graded already: those
    with a grade on every row. One real attack among them is enough."""
    raw, found = _read(body), {}
    if "IncidentGrade" in raw.columns:
        for incident, grade in raw.select("IncidentId", "IncidentGrade").iter_rows():
            found.setdefault(str(_number("IncidentId", incident)), set()).add(grade)
    return {i: next(g for g in LABELS if g in grades) for i, grades in found.items() if None not in grades}


def to_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf)
    return buf.getvalue()


def save(store, df: pl.DataFrame, org_id: int, owner: str, role: str = "uploader",
         grades: dict[str, str] | None = None) -> tuple[list[tuple[str, str]], list[str]]:
    """Keeps the upload (Postgres survives restarts; the file is what the readers scan) and queues its incidents.
    Rows that are in an earlier file too are left out: counted twice, they can change an incident's grade.
    `grades`: grades_in() the file. They count as given by the owner, who knew the alerts in it.
    Returns its incidents, and the cases that have new alerts but stay as a person decided them."""
    grades = grades or {}
    keys = sorted((str(org_id), str(i)) for i in df["IncidentId"].unique().to_list())
    added = {}
    if uploads := store.uploads(org_id):  # not from the disk: a restarted Space takes uploads before restore()
        # shortcut: reads all files of the organisation each time; keep one hash per row once that is slow
        earlier = pl.concat([pl.read_parquet(u["data"]) for u in uploads])
        df = df.join(earlier, how="anti", nulls_equal=True,
                     on=[c for c in GUIDE_COLUMNS if c != "Id"])  # the Id tells the row's place in its file too
        known = df.join(earlier, how="semi", on="IncidentId").group_by("IncidentId").len()
        added = {f"{org_id}:{i}": rows for i, rows in known.iter_rows() if str(i) not in grades}
    data = to_bytes(df)
    upload_id = store.add_upload(org_id, owner, data)
    UPLOADS.mkdir(parents=True, exist_ok=True)
    aside = UPLOADS / f"{upload_id}.tmp"
    aside.write_bytes(data)
    aside.rename(UPLOADS / f"{upload_id}.parquet")  # in one step: the worker may be reading the folder right now
    decided = store.add_alerts(added)  # after the file: a worker that hears of the rows has to find them
    said = {lb["case_id"]: lb["grade"] for lb in store.labels() if lb["source"] == "upload"}
    # what the file before said is not news: a grade that was corrected here since then stands
    news = {case: grade for i, grade in grades.items() if said.get(case := f"{org_id}:{i}") != grade}
    if news:
        store.record_grades(news, owner, role, "upload")  # before the others are queued: they are scored with these
    store.enqueue_all(keys, source=f"upload:{owner}")
    if news:
        store.grade_again(org_id)
    return keys, decided


def restore(store) -> int:
    """Writes back upload files missing on this disk (a restarted Space starts empty). Returns how many."""
    UPLOADS.mkdir(parents=True, exist_ok=True)
    empty = UPLOADS / "_empty.parquet"  # keeps the readers' file pattern non-empty
    if not empty.exists():
        pl.DataFrame(schema=SCHEMA).write_parquet(empty)
    written = 0
    for u in store.uploads():
        path = UPLOADS / f"{u['upload_id']}.parquet"
        if not path.exists():
            path.write_bytes(u["data"])
            written += 1
    return written


def new_upload_id() -> str:
    return uuid.uuid4().hex


def encode(data: bytes) -> str:
    return base64.b64encode(data).decode()


def decode(text: str) -> bytes:
    return base64.b64decode(text)
