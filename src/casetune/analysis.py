"""Why a system loses points: every mistake gets one category, and the worst sources are listed.

python -m casetune.analysis --units data/units/test-large.jsonl --predictions runs/x.jsonl --name x
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .gen.build import read
from .metrics import cites, is_grounded, match, parse_items, to_items
from .schema import Item, Unit


def mistakes(unit: Unit, completion: str) -> list[tuple[str, str]]:
    """(category, detail) for everything that cost grounded F1."""
    raw = parse_items(completion)
    if raw is None:
        return [("invalid_json", completion[:160])]
    predicted = to_items(raw)
    ignored = {id(p) for p, _ in match(predicted, unit.unreadable, unit)}
    pairs = match(predicted, unit.gold, unit)
    out = []
    for p, _ in pairs:
        if not is_grounded(p, unit):
            category = "quote_not_in_source" if not cites(p, unit) else "quote_does_not_state_value"
            out.append((category, f"{p.field}={p.value} | quote: {p.quote[:120]}"))
    matched_p = {id(p) for p, _ in pairs}
    missed: list[Item] = [g for g in unit.gold if g not in [g2 for _, g2 in pairs]]
    for p in predicted:
        if id(p) in matched_p or id(p) in ignored:
            continue
        twin = next((g for g in missed if g.field == p.field), None)
        if twin:
            missed.remove(twin)
            out.append(("wrong_value", f"{p.field}: said {p.value}, source says {twin.value}"))
        elif any(g.field == p.field for g in unit.gold):
            out.append(("extra_value", f"{p.field}={p.value}"))
        else:
            out.append(("invented_field", f"{p.field}={p.value}"))
    out += [("missed", f"{g.field}={g.value} | {g.quote[:120]}") for g in missed]
    return out


def report(units: list[Unit], predictions: dict[str, str], worst: int = 10) -> dict[str, Any]:
    found = {u.unit_id: mistakes(u, predictions[u.unit_id]) for u in units}
    counts: Counter[str] = Counter(c for items in found.values() for c, _ in items)
    by_field: Counter[str] = Counter(
        d.split("=")[0].split(":")[0] for items in found.values() for c, d in items if c != "invalid_json"
    )
    ranked = sorted(units, key=lambda u: (-len(found[u.unit_id]), u.unit_id))[:worst]
    return {
        "mistakes_by_category": dict(counts.most_common()),
        "mistakes_by_field": dict(by_field.most_common()),
        "worst": [
            {"unit_id": u.unit_id, "scan": u.scan, "text": u.text, "mistakes": found[u.unit_id]}
            for u in ranked
            if found[u.unit_id]
        ],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args(argv)
    units = read(args.units)
    rows = map(json.loads, args.predictions.read_text(encoding="utf-8").splitlines())
    result = report(units, {r["unit_id"]: r["completion"] for r in rows})
    out = Path("results/errors") / f"{units[0].split}-{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out, result["mistakes_by_category"])


if __name__ == "__main__":
    main()
