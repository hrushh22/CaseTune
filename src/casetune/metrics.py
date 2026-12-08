"""Scoring predictions against gold. The primary metric is grounded field F1.

A predicted item is *grounded* when it matches a gold item (field and value) AND cites this source with a
quote that is short, appears in the source, and states the value.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

from rapidfuzz import fuzz

from .schema import FIELDS, ITEM_KEYS, Item, Unit
from .values import quote_supports, same_value

MAX_QUOTE_WORDS = 40
QUOTE_MATCH = 90


def parse_items(completion: str) -> list[dict[str, Any]] | None:
    """The model's JSON list, or None if it is not one."""
    text = re.sub(r"(?s)<think>.*?</think>", "", completion).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list) or not all(isinstance(d, dict) for d in data):
        return None
    return data


def is_valid_item(d: dict[str, Any]) -> bool:
    return (
        all(k in d for k in ITEM_KEYS)
        and d["field"] in FIELDS
        and isinstance(d["value"], str | int | float)
        and isinstance(d["quote"], str)
    )


def to_items(raw: Iterable[dict[str, Any]]) -> list[Item]:
    return [
        Item(d["field"], str(d["value"]), d["quote"], str(d["source_id"]), d["page"]) for d in raw if is_valid_item(d)
    ]


def _flat(text: str) -> str:
    return " ".join(text.split()).casefold()


def quote_found(quote: str, source_text: str) -> bool:
    q, s = _flat(quote), _flat(source_text)
    if len(q) < 3 or len(q.split()) > MAX_QUOTE_WORDS or len(q) > len(s) + 3:
        return False
    return q in s or fuzz.partial_ratio(q, s) >= QUOTE_MATCH


def cites(item: Item, unit: Unit) -> bool:
    """The quote exists on the source the item points to."""
    return item.source_id == unit.source_id and item.page == unit.page and quote_found(item.quote, unit.text)


def is_grounded(item: Item, unit: Unit) -> bool:
    return cites(item, unit) and quote_supports(FIELDS[item.field][0], item.value, item.quote)


def match(predicted: list[Item], gold: list[Item], unit: Unit) -> list[tuple[Item, Item]]:
    """One-to-one (predicted, gold) pairs with the same field and value, grounded predictions first."""
    free = list(gold)
    pairs = []
    for p in sorted(predicted, key=lambda i: not is_grounded(i, unit)):
        for g in free:
            if p.field == g.field and same_value(FIELDS[g.field][0], p.value, g.value):
                pairs.append((p, g))
                free.remove(g)
                break
    return pairs


def score_unit(unit: Unit, completion: str) -> Counter[str]:
    """Counts for one unit. Metrics are ratios of summed counts, see `summarize`."""
    c: Counter[str] = Counter(units=1)
    raw = parse_items(completion)
    c["valid_json"] = int(raw is not None and all(is_valid_item(d) for d in raw))
    predicted = to_items(raw or [])

    # an item the OCR destroyed is neither a hit nor a mistake
    ignored = {id(p) for p, _ in match(predicted, unit.unreadable, unit)}
    pairs = match(predicted, unit.gold, unit)
    matched = {id(p) for p, _ in pairs}
    predicted = [p for p in predicted if id(p) in matched or id(p) not in ignored]

    c["predicted"] = len(predicted)
    c["gold"] = len(unit.gold)
    c["correct"] = len(pairs)
    c["grounded"] = sum(is_grounded(p, unit) for p, _ in pairs)
    c["cited"] = sum(cites(p, unit) for p in predicted)
    c["gold_money"] = sum(FIELDS[g.field][0] == "money" for g in unit.gold)
    c["correct_money"] = sum(FIELDS[g.field][0] == "money" for _, g in pairs)
    return c


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def _f1(hits: float, predicted: float, gold: float) -> float:
    return _ratio(2 * hits, predicted + gold)


def summarize(c: Counter[str]) -> dict[str, float]:
    return {
        "grounded_f1": _f1(c["grounded"], c["predicted"], c["gold"]),
        "field_f1": _f1(c["correct"], c["predicted"], c["gold"]),
        "precision": _ratio(c["correct"], c["predicted"]),
        "recall": _ratio(c["correct"], c["gold"]),
        "citation_precision": _ratio(c["cited"], c["predicted"]),
        "money_exact": _ratio(c["correct_money"], c["gold_money"]),
        "json_validity": _ratio(c["valid_json"], c["units"]),
    }
