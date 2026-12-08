"""The rules baseline: ClearCase's own no-model extractor, mapped onto this task's fields."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from .schema import Item, Unit
from .values import find_amounts, find_dates

CLEARCASE = Path(__file__).resolve().parents[2] / "vendor" / "ClearCase" / "backend"
AMOUNT_FIELDS = {
    "bill": "billed_amount",
    "lien": "lien_amount",
    "coverage": "policy_limit",
    "demand": "demand_amount",
    "offer": "offer_amount",
}
DATE_FIELDS = {"client_event": "incident_date", "treatment": "service_date", "deadline": "filing_deadline"}


def _items(unit: Unit, ftype: str, quote: str) -> list[Item]:
    out = []

    def add(name: str, value: str) -> None:
        out.append(Item(name, value, quote, unit.source_id, unit.page))

    amounts, dates = find_amounts(quote), find_dates(quote)
    if ftype in AMOUNT_FIELDS and amounts:
        add(AMOUNT_FIELDS[ftype], amounts[0])
    if ftype in DATE_FIELDS and dates:
        add(DATE_FIELDS[ftype], dates[0])
    if ftype == "injury" and ":" in quote:
        add("diagnosis", quote.split(":", 1)[1].strip(" .|"))
    return out


def extract(unit: Unit) -> list[Item]:
    if str(CLEARCASE) not in sys.path:
        sys.path.insert(0, str(CLEARCASE))
    from app.agents import extraction

    source: dict[str, Any] = {
        "source_type": unit.source_type,
        "source_id": unit.source_id,
        "text": unit.text,
        "date": None,
        "title": unit.text.split(":")[0],
        "meta": {},
    }
    if unit.source_type in ("note", "communication"):
        facts = extraction.heuristic_facts([source])
    elif unit.source_type == "custom_field":
        facts = extraction.structured_facts([source])
    else:
        pages = [{"page": unit.page, "text": unit.text}]
        facts = extraction.heuristic_doc_facts({"id": unit.source_id, "doc_type": "medical_record"}, pages)
        # document pages get the same sentence cues as notes
        facts += extraction.heuristic_facts([{**source, "source_type": "note"}])
    found: dict[tuple[str, str], Item] = {}
    for fact in facts:
        for item in _items(unit, fact.type, fact.quote):
            found.setdefault((item.field, item.value), item)
    return list(found.values())


# ---------------------------------------------------------------- keyword rules
# A stronger no-model baseline: cues an engineer would collect from the TRAINING wordings only.

_CUES: list[tuple[str, str, str]] = [  # (field, value kind, cue)
    ("filing_deadline", "date", r"statute|\bSOL\b|must be filed"),
    ("incident_date", "date", r"date of (loss|incident)|\bDOI\b|collision|accident|incident"),
    ("service_date", "date", r"date of service|\bDOS\b|seen on|treated on"),
    ("lien_amount", "money", r"\blien\b"),
    ("policy_limit", "money", r"bodily injury|BI limit|per person"),
    ("demand_amount", "money", r"\bdemand"),
    ("offer_amount", "money", r"\boffer"),
    ("lost_wages", "money", r"lost (wages|earnings)|wage loss"),
    ("billed_amount", "money", r"total charges|total billed|charges total|amount billed"),
]
_LABELS: list[tuple[str, str]] = [  # (field, pattern with the value in group 1)
    ("client_name", r"(?:Patient|Our client|Client name|RE|Claimant):\s*([A-Z][\w'-]+ [A-Z][\w'-]+)"),
    ("defendant_name", r"(?:Your insured|At-fault party|Defendant|Other driver / owner):\s*([^|]+)"),
    ("insurer_name", r"(?:Carrier|Liability insurer|adjuster at)[:\s]\s*([^|.]+)"),
    ("lienholder_name", r"(?:Lienholder|Health plan):\s*([^|]+)"),
    ("provider_name", r"(?:Provider|Treating facility|Records received from):?\s*([^|.]+)"),
    ("diagnosis", r"(?:Diagnosis|Assessment|Impression|Dx)(?: [A-Z0-9.]+)?:\s*([^(|]+)"),
    ("recommended_procedure", r"(?:Plan: recommend|Recommendation:|advised)\s+([^;.|]+)"),
    ("performed_procedure", r"(?:Procedure performed:|underwent|Completed today:)\s+([^.|]+)"),
    ("prior_condition", r"(?:Past history:|patient had|PMH \(pre-accident\):)\s+(.+?)(?: before this accident|[.|]|$)"),
]
_CLAIM = re.compile(r"claim[^\n]{0,25}?\b([A-Z]{2}-\d{2}-\d{6})", re.I)
_ICD = re.compile(r"\b([STM]\d{2}\.[0-9A-Z]{1,4})\b")


def keyword_extract(unit: Unit) -> list[Item]:
    found: dict[tuple[str, str], Item] = {}

    def add(name: str, value: str, quote: str) -> None:
        value = value.strip(" .|:-")
        if value:
            found.setdefault((name, value), Item(name, value, quote, unit.source_id, unit.page))

    for line in unit.text.splitlines():
        for name, kind, cue in _CUES:
            values = find_dates(line) if kind == "date" else find_amounts(line)
            if values and re.search(cue, line, re.I):
                add(name, values[0], line)
                break
        for name, pattern in _LABELS:
            if m := re.search(pattern, line):
                add(name, m.group(1), line)
        if m := _CLAIM.search(line):
            add("claim_number", m.group(1), line)
        for code in _ICD.findall(line):
            add("icd10_code", code, line)
    return list(found.values())
