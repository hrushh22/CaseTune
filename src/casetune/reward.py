"""The GRPO reward: checks a program can run on one completion. Components are in [0, 1] and logged apart.

Anti-hacking choices: value credit is F1 (neither silence nor dumping pays), grounding credit goes only to
quotes that are short and state the value, and invented fields, long quotes and duplicates are penalized.
"""

from __future__ import annotations

from collections.abc import Mapping

from .metrics import MAX_QUOTE_WORDS, is_valid_item, match, parse_items, quote_found, to_items
from .schema import FIELDS, Unit
from .values import normalize, quote_supports

WEIGHTS: dict[str, float] = {"schema": 0.1, "grounding": 0.3, "value": 0.5, "money": 0.1}
PENALTIES: dict[str, float] = {"invented": 0.2, "long_quote": 0.2, "duplicate": 0.2}
NO_GROUNDING: dict[str, float] = {**WEIGHTS, "grounding": 0.0}  # the ablation


def components(unit: Unit, completion: str) -> dict[str, float]:
    zero = dict.fromkeys([*WEIGHTS, *PENALTIES], 0.0)
    raw = parse_items(completion)
    if raw is None:
        return zero
    items = to_items(raw)
    ignored = {id(p) for p, _ in match(items, unit.unreadable, unit)}
    matched = {id(p) for p, _ in match(items, unit.gold, unit)}
    items = [p for p in items if id(p) in matched or id(p) not in ignored]
    schema = sum(is_valid_item(d) for d in raw) / len(raw) if raw else 1.0

    if not items:
        # saying nothing is right only when there is nothing to find
        empty = 1.0 if not unit.gold else 0.0
        return {**zero, "schema": schema, "grounding": empty, "value": empty, "money": empty}

    grounded = [
        p.source_id == unit.source_id
        and p.page == unit.page
        and quote_found(p.quote, unit.text)
        and quote_supports(FIELDS[p.field][0], p.value, p.quote)
        for p in items
    ]
    money = [p for p in items if FIELDS[p.field][0] == "money"]
    if money:
        money_score = sum(quote_supports("money", p.value, p.quote) for p in money) / len(money)
    else:
        money_score = 0.0 if any(FIELDS[g.field][0] == "money" for g in unit.gold) else 1.0

    gold_fields = {g.field for g in [*unit.gold, *unit.unreadable]}
    keys = [(p.field, normalize(FIELDS[p.field][0], p.value), " ".join(p.quote.split())) for p in items]
    gold_keys = [(g.field, normalize(FIELDS[g.field][0], g.value), " ".join(g.quote.split())) for g in unit.gold]
    extra_copies = sum(max(0, keys.count(k) - max(1, gold_keys.count(k))) for k in set(keys))
    return {
        "schema": schema,
        "grounding": sum(grounded) / len(items),
        "value": 2 * len(matched) / (len(items) + len(unit.gold)),
        "money": money_score,
        "invented": sum(p.field not in gold_fields for p in items) / len(items),
        "long_quote": sum(len(p.quote.split()) > MAX_QUOTE_WORDS for p in items) / len(items),
        "duplicate": extra_copies / len(items),
    }


def total(parts: Mapping[str, float], weights: Mapping[str, float] = WEIGHTS) -> float:
    score = sum(weights[k] * parts[k] for k in weights) / sum(weights.values())
    score -= sum(w * parts[k] for k, w in PENALTIES.items())
    return min(1.0, max(0.0, score))
