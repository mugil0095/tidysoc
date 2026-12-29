"""Checks what the agents' explanations claim against the evidence they were shown.

Only claims that code can decide: the model's grade, the grades of similar incidents, new addresses and devices, earlier
incidents, how many alerts, verdicts, threat families, ATT&CK techniques and numbers. The rest needs a reader.
"""

import re

_GRADE = r"\b(true|benign|false)[ -]?positives?\b"
_DENIED = re.compile(r"\b(?:no|not|never|nor|zero|without|lack\w*|absence)\b", re.I)
_NUMBER = r"(?<![\w.])\d+(?:\.\d+)?(?![\w]|\.\d)"
_KINDS = {"file": r"files?", "url": r"urls?", "process": r"process(?:es)?", "machine": r"machines?|devices?", "mailbox": r"mailbox(?:es)?",
          "mail": r"e-?mails?|mail|messages?"}
_THINGS = (rf"((?:\b(?:{'|'.join(_KINDS.values())}|clusters?|entit(?:y|ies)|components?|attachments?|ips?|address(?:es)?|users?|accounts?|and|the|all"
           r"|related|associated|inbound|multiple|several)\b[\s,/]*)+)")  # "mail messages, URLs, and file entities"


def _facts(evidence: str) -> dict:
    lines = evidence.splitlines()

    def of(prefix: str) -> str:
        return "\n".join(line for line in lines if line.startswith(prefix))
    history, summary = of("hist:"), "\n".join(line for line in lines if "| incident_summary |" in line)
    alerts = re.search(r"\balerts=(\d+)", summary)
    model = re.search(r"; pred=(\w+)", of("model:"))
    return {"model": model and model[1].lower(), "similar": {g.lower() for g in re.findall(r"'grade': '(\w+)'", of("sim:"))},
            "ip": "is_new_ip=True" in history, "device": "is_new_device=True" in history,
            "unseen": {what for what in ("ip", "device") if re.search(rf"^hist:{what}\w*:.*\| prior_incidents=0;", history, re.M | re.I)},
            "country": "country_id_changed=True" in history, "volume": "is_unusual_volume=True" in history,
            "earlier": [int(n) for n in re.findall(r"prior_incidents=(\d+)", history)],
            "alerts": int(alerts[1]) if alerts else 0, "malicious": "=Malicious" in evidence,
            "judged": {(kind[1].lower(), v.lower()) for line in lines if (kind := re.search(r"EntityType=(\w+)", line))
                       for v in re.findall(r"(?:LastVerdict|SuspicionLevel)=(\w+)", line)}}


def _claims(text: str, evidence: str):
    f = _facts(evidence)

    def said(pattern: str):
        """Each match, and whether its clause denies it ("no new device", "no unusual volume, new device or ...")."""
        for m in re.finditer(pattern, text, re.I):
            clause = re.split(r"[.;]\s|\band\b", text[:m.start()])[-1]
            if not (re.match(r"(?:,(?: \w+){1,4})*,? n?or\b", text[m.end():]) or re.search(r"\bn?or\s*$", clause)):  # not in a list
                clause = clause.split(", ")[-1]
            yield m, bool(_DENIED.search(clause) or _DENIED.match(m[0]))

    for m, _ in said(r"\bmodel\b(?:(?!\bsimilar\b|\band grade\b)[^.,;])*?" + _GRADE):
        yield m[0], m[1].lower() + "positive" == f["model"]
    for m, _ in said(_GRADE + r"(?: \w+){0,4} by the (?:phase 1 )?model\b"):
        yield m[0], m[1].lower() + "positive" == f["model"]
    for m, _ in said(r"\bsimilar\b(?:(?!\bmodel\b)[^.;])*?" + _GRADE):
        yield m[0], m[1].lower() + "positive" in f["similar"]
    for m, denied in said(r"\bsimilar\w*(?: \w+){0,3} incidents?\b"):
        yield m[0], bool(f["similar"]) != denied
    for what, noun in (("ip", r"IPs?\b"), ("device", r"devices?\b"), ("country", r"(?:country|location)\b")):
        new = r"(?:new|novel|first[- ]seen|unseen|unfamiliar|unusual)"
        for m, denied in said(rf"\b{new}(?: and \w+)?(?: \w+)? {noun}|\b{noun}(?: address)?(?:es)? (?:is|was|are|were) {new}\b"):
            yield m[0], not f[what] if denied else f[what] or what in f["unseen"]
    for m, denied in said(r"\b(?:unusual|abnormal|anomalous) (?:\w+ )?volume"):
        yield m[0], f["volume"] != denied
    for m, denied in said(r"\b(?:prior|previous|earlier|past)(?: (?!similar)\w+){0,2} incidents?\b"):
        if grade := re.search(_GRADE, m[0], re.I):  # only the similar incidents come with a grade
            yield m[0], (grade[1].lower() + "positive" in f["similar"]) != denied
        elif not re.search(r"\bsimilar\w*(?: \w+){0,2} $", text[:m.start()], re.I):  # "similar past incidents": checked above
            yield m[0], (0 in f["earlier"]) if denied else any(f["earlier"])
    for m, _ in said(r"\b(?:a |one )?single (?:[\w&-]+ ){0,4}alert\b"):
        yield m[0], f["alerts"] == 1
    for m, _ in said(r"\b(?:multiple|several|two|three) (?:[\w&-]+ ){0,4}alerts\b"):
        yield m[0], f["alerts"] > 1
    for m, denied in said(r"\bmalicious (?:\w+ ){0,2}verdicts?\b|\bverdicts?(?: \w+){0,2} malicious\b"):
        yield m[0], f["malicious"] != denied
    word = r"(?:an? )?(?P<word>malicious|suspicious)"
    for m, denied in (*said(rf"\b{word} verdicts? (?:on|for|across|associated with) {_THINGS}"),
                      *said(rf"{_THINGS}(?<!, )(?:(?:is |are |was |were )?(?:flagged|judged|identified|marked) (?:with|as)|with|has|have) {word}\b(?: last)?(?: verdict)?")):
        words = ("malicious",) if m["word"].lower() == "malicious" else ("suspicious", "malicious")
        for kind, noun in _KINDS.items():
            if re.search(rf"\b(?:{noun})\b", next(g for g in m.groups() if g != m["word"]), re.I):
                kinds = ("mailmessage", "mailcluster") if kind == "mail" else (kind,)
                yield f"{words[0]} {kind}", any((k, w) in f["judged"] for k in kinds for w in words) != denied
    for m, _ in said(r"\b([\w!:/.-]+) threat family\b"):
        if m[1] != m[1].lower():  # a name, not "a suspicious threat family"
            yield m[0], m[1] in evidence
    for m, _ in said(r"\bT\d{4}(?:\.\d{3})?\b"):
        yield m[0], m[0].upper() in evidence
    seen = set(re.findall(r"\d+(?:\.\d+)?", evidence))
    shares = [float(n) for n in seen if "." in n]
    for m, _ in said(_NUMBER):
        n = m[0]
        if len(n) > 1:  # single digits are nearly always in the evidence somewhere
            step = 10.0 ** -len(n.partition(".")[2])
            yield n, n in seen or any(abs(s * k - float(n)) < step for s in shares for k in (1, 100))


def check(text: str, evidence: str) -> tuple[int, list[str]]:
    """How many claims in `text` could be checked, and those the evidence does not bear out."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    found = dict(_claims(text, evidence))
    return len(found), [claim for claim, holds in found.items() if not holds]
