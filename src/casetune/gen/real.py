"""Converts the real datasets (scripts/fetch_data.py) into units.

Splits are by document, so no contract or receipt appears in two of them. `read`/`write` live in build.py.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from ..schema import FIELDS, Item, Unit
from ..values import normalize, quote_supports
from .world import Pool

CUAD_FIELDS = {
    "Document Name": "document_name",
    "Parties": "party_name",
    "Agreement Date": "agreement_date",
    "Effective Date": "effective_date",
    "Renewal Term": "renewal_term",
    "Governing Law": "governing_law",
    "Termination For Convenience": "termination_for_convenience",
    "Anti-Assignment": "anti_assignment",
    "License Grant": "license_grant",
    "Audit Rights": "audit_rights",
    "Cap On Liability": "cap_on_liability",
    "Insurance": "insurance",
}
CORD_FIELDS = {
    "menu.nm": "item_name",
    "menu.price": "item_price",
    "sub_total.subtotal_price": "subtotal_price",
    "sub_total.tax_price": "tax_price",
    "total.total_price": "total_price",
    "total.cashprice": "cash_paid",
    "total.changeprice": "change_due",
}
PAGE_CHARS = 1800
SPAN_WORDS = 40
EMPTY_SHARE = 0.15  # of contract pages with nothing to extract, to keep


def _bucket(key: str) -> float:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def pages(text: str, size: int = PAGE_CHARS) -> list[tuple[int, int]]:
    """(start, end) windows of at most `size` characters, cut at line or sentence ends."""
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = max(text.rfind("\n", start + size // 2, end), text.rfind(". ", start + size // 2, end))
            end = cut + 1 if cut > start else end
        out.append((start, end))
        start = end
    return out


def contract_units(entry: dict[str, Any], index: int, split: str) -> list[Unit]:
    paragraph = entry["paragraphs"][0]
    text = paragraph["context"]
    spans = []
    for qa in paragraph["qas"]:
        field = CUAD_FIELDS.get(qa["id"].split("__")[-1])
        if field:
            spans += [(a["answer_start"], a["text"], field) for a in qa["answers"]]
    case_id, source_id = f"{split}-{index:04d}", f"contract-{index}"
    units = []
    for number, (start, end) in enumerate(pages(text), 1):
        body = text[start:end].strip()
        if not body:
            continue
        gold: dict[tuple[str, str], Item] = {}
        for at, span, field in sorted(spans):
            if start <= at and at + len(span) <= end:
                quote = " ".join(span.split()[:SPAN_WORDS])
                key = (field, normalize("text", quote))
                if key[1]:
                    gold.setdefault(key, Item(field, quote, quote, source_id, number))
        if not gold and _bucket(f"{case_id}/{number}") > EMPTY_SHARE:
            continue
        units.append(
            Unit(
                f"{case_id}/{number:03d}",
                case_id,
                split,
                "document",
                source_id,
                number,
                body,
                list(gold.values()),
                "cuad",
                task="contracts",
            )
        )
    return units


def contracts(raw: Path, train_cap: int = 3200) -> dict[str, list[Unit]]:
    path = raw / "cuad" / "CUAD_v1.json"
    if not path.exists():
        return {}
    data = sorted(json.loads(path.read_text(encoding="utf-8"))["data"], key=lambda e: _bucket(e["title"]))
    # holdout first, so changing the training cap can never move a contract into it
    plan = [("contracts-holdout", 40), ("contracts-test", 50), ("contracts-dev", 20), ("contracts-train", len(data))]
    out: dict[str, list[Unit]] = {}
    at = 0
    for split, count in plan:
        chunk = data[at : at + count]
        units = [u for i, entry in enumerate(chunk) for u in contract_units(entry, at + i, split)]
        out[split] = sorted(units, key=lambda u: _bucket(u.unit_id))[:train_cap] if split.endswith("train") else units
        at += count
    return out


def receipt_unit(truth: dict[str, Any], index: int, split: str) -> Unit | None:
    """Rebuilds the receipt's printed rows from word boxes; gold quotes are those rows."""
    words = []
    for line_no, line in enumerate(truth["valid_line"]):
        for w in line["words"]:
            q = w["quad"]
            words.append((float(q["y1"] + q["y4"]) / 2, float(q["x1"]), float(q["y4"] - q["y1"]), w["text"], line_no))
    if not words:
        return None
    words.sort()
    height = sorted(w[2] for w in words)[len(words) // 2] or 10.0
    rows: list[list[tuple[float, float, float, str, int]]] = [[words[0]]]
    for w in words[1:]:
        if w[0] - rows[-1][-1][0] <= 0.6 * height:
            rows[-1].append(w)
        else:
            rows.append([w])
    texts = [" ".join(w[3] for w in sorted(row, key=lambda w: w[1])) for row in rows]
    row_of = {w[4]: text for row, text in zip(rows, texts, strict=True) for w in row}

    case_id = f"{split}-{index:04d}"
    gold: dict[tuple[str, str], Item] = {}
    unreadable: list[Item] = []
    for line_no, line in enumerate(truth["valid_line"]):
        field = CORD_FIELDS.get(line["category"])
        if not field:
            continue
        value = " ".join(w["text"] for w in line["words"] if not w.get("is_key"))
        kind = FIELDS[field][0]
        if not normalize(kind, value):
            continue
        quote = row_of[line_no]
        item = Item(field, value, quote, "receipt", 1)
        if quote_supports(kind, value, quote):
            gold.setdefault((field, normalize(kind, value)), item)
        else:
            unreadable.append(item)
    return Unit(
        f"{case_id}/001",
        case_id,
        split,
        "document",
        "receipt",
        1,
        "\n".join(texts),
        list(gold.values()),
        "cord",
        scan=True,
        task="receipts",
        unreadable=unreadable,
    )


def receipts(raw: Path) -> dict[str, list[Unit]]:
    out = {}
    for source, split in (("train", "receipts-train"), ("validation", "receipts-dev"), ("test", "receipts-test")):
        path = raw / "cord" / f"{source}.jsonl"
        if not path.exists():
            continue
        units = [
            receipt_unit(json.loads(line), i, split)
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines())
        ]
        out[split] = [u for u in units if u]
    return out


# findings that say something is normal or absent; they state none of the case fields
_NORMAL = re.compile(
    r"\b(clear to auscultation|within normal limits|unremarkable|no acute distress|nontender|"
    r"non-tender|regular rate|normocephalic|supple|intact|no clubbing|no edema|afebrile|alert and "
    r"oriented)\b",
    re.I,
)
_SKIP = re.compile(
    r"\d|\b(history|diagnos|fracture|tear|strain|sprain|herniat|protrusion|concussion|contusion|"
    r"surgery|injection|therapy|accident|injur|except|but|however|Dr\.)",
    re.I,
)


def clinical_lines(raw: Path, pool: Pool) -> list[str]:
    """Real exam-finding sentences from MTSamples, split between the two wording pools."""
    path = raw / "mtsamples" / "mtsamples.csv"
    if not path.exists():
        print("note: no MTSamples file; clinical pages are built without real findings", file=sys.stderr)
        return []
    found: set[str] = set()
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for sentence in re.split(r"(?<=\.)[\s,]+", row.get("transcription") or ""):
                s = sentence.strip(" ,:")
                if 25 <= len(s) <= 110 and _NORMAL.search(s) and not _SKIP.search(s) and ":," not in s:
                    found.add(s)
    return sorted(s for s in found if (_bucket(s) < 0.3) == (pool == "unseen"))
