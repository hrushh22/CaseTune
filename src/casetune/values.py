"""Normalizing and comparing extracted values."""

from __future__ import annotations

import re
from datetime import date

from rapidfuzz import fuzz

from .schema import Kind

MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
_MONTH = "|".join(f"{m[:3]}(?:{m[3:]})?" if len(m) > 3 else m for m in MONTHS)
_DATE_PATTERNS = [
    re.compile(r"\b(?P<y>(?:19|20)\d\d)-(?P<m>\d\d?)-(?P<d>\d\d?)\b"),
    re.compile(r"\b(?P<m>\d\d?)/(?P<d>\d\d?)/(?P<y>(?:19|20)?\d\d)\b"),
    re.compile(rf"\b(?P<mon>{_MONTH})\.?\s+(?P<d>\d\d?)(?:st|nd|rd|th)?,?\s+(?P<y>(?:19|20)\d\d)\b", re.I),
    re.compile(rf"\b(?P<d>\d\d?)[\s-](?P<mon>{_MONTH})\.?[\s-](?P<y>(?:19|20)\d\d)\b", re.I),
]
_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d{1,2})?|\b\d{1,3}(?:,\d{3})+(?:\.\d{2})?\b|\b\d+\.\d{2}\b")
_TITLES = re.compile(r"\b(?:dr|mr|mrs|ms|md|m d|do|dpt|dc|np|pa|inc|llc|co|company)\b")


def find_dates(text: str) -> list[str]:
    """Every date written in `text`, as ISO strings."""
    out = []
    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            g = match.groupdict()
            month = int(g["m"]) if g.get("m") else [m[:3] for m in MONTHS].index(g["mon"][:3].lower()) + 1
            year = int(g["y"])
            if year < 100:
                year += 2000
            try:
                out.append(date(year, month, int(g["d"])).isoformat())
            except ValueError:
                continue
    return out


def find_amounts(text: str) -> list[str]:
    """Every money amount written in `text`, as strings with two decimals."""
    return [f"{float(m.group().replace('$', '').replace(',', '').strip()):.2f}" for m in _MONEY.finditer(text)]


def normalize(kind: Kind, raw: str) -> str:
    text = " ".join(str(raw).split())
    if kind == "date":
        found = find_dates(text)
        return found[0] if found else text.lower()
    if kind == "money":
        try:
            return f"{float(text.replace('$', '').replace(',', '').strip()):.2f}"
        except ValueError:
            found = find_amounts(text)
            return found[0] if found else text.lower()
    if kind == "number":  # receipts write thousands as "75,000" or "75.000"
        return re.sub(r"\D", "", re.sub(r"[.,]00$", "", text))
    if kind == "code":
        return re.sub(r"[^A-Z0-9.]", "", text.upper()).rstrip(".")
    words = re.sub(r"[^a-z0-9]+", " ", text.lower())
    if kind == "name":
        words = _TITLES.sub(" ", words)
    return " ".join(words.split())


def same_value(kind: Kind, predicted: str, gold: str) -> bool:
    a, b = normalize(kind, predicted), normalize(kind, gold)
    if not a or not b:
        return False
    if kind == "text":
        # wording may differ a little; a short fragment of a long answer must not count
        return fuzz.token_sort_ratio(a, b) >= 75
    return a == b


def quote_supports(kind: Kind, value: str, quote: str) -> bool:
    """Does the quote itself state the value?"""
    wanted = normalize(kind, value)
    if not wanted:
        return False
    if kind == "date":
        return wanted in find_dates(quote)
    if kind == "money":
        return wanted in find_amounts(quote)
    if kind == "number":
        return wanted in [normalize("number", t) for t in re.findall(r"\d[\d.,]*", quote)]
    if kind == "code":
        return wanted in normalize("code", quote)
    # compared without spaces: OCR often runs words together ("neckpain")
    found = normalize(kind, quote).replace(" ", "")
    return fuzz.partial_ratio(wanted.replace(" ", ""), found) >= (90 if kind == "name" else 70)
