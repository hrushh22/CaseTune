"""Builds site/data.json for the results explorer: a fixed sample of test sources and what each system said.

    python scripts/build_demo.py --system "Keyword rules=runs/keywords" --system "SFT + GRPO=runs/grpo-4b"

Each system folder holds <split>.jsonl prediction files. Nothing here is typed by hand.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from casetune.gen.build import read
from casetune.metrics import cites, is_grounded, match, parse_items, score_unit, summarize, to_items
from casetune.prompt import system
from casetune.schema import TASKS, Unit

SPLITS = {"test-large": 40, "contracts-test": 12, "receipts-test": 12}


def judged(unit: Unit, completion: str) -> dict[str, Any]:
    items = to_items(parse_items(completion) or [])
    right = {id(p) for p, _ in match(items, unit.gold, unit)}
    rows = [
        {
            **i.to_dict(),
            "correct": id(i) in right,
            "cited": cites(i, unit),
            "grounded": id(i) in right and is_grounded(i, unit),
        }
        for i in items
    ]
    scores = summarize(score_unit(unit, completion))
    return {"items": rows, "grounded_f1": round(scores["grounded_f1"], 3), "valid": parse_items(completion) is not None}


def sample(units: list[Unit], count: int) -> list[Unit]:
    """The same sources every time, chosen by hash so nobody picks the flattering ones."""
    usable = [u for u in units if u.gold]
    return sorted(usable, key=lambda u: hashlib.sha256(u.unit_id.encode()).hexdigest())[:count]


def build(units_dir: Path, systems: dict[str, Path]) -> dict[str, Any]:
    sources = []
    for split, count in SPLITS.items():
        path = units_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        answers = {}
        for name, folder in systems.items():
            file = folder / f"{split}.jsonl"
            if file.exists():
                rows = map(json.loads, file.read_text(encoding="utf-8").splitlines())
                answers[name] = {r["unit_id"]: r["completion"] for r in rows}
        for unit in sample(read(path), count):
            sources.append(
                {
                    "id": unit.unit_id,
                    "task": unit.task,
                    "source_id": unit.source_id,
                    "page": unit.page,
                    "kind": unit.source_type,
                    "scan": unit.scan,
                    "text": unit.text,
                    "gold": [i.to_dict() for i in unit.gold],
                    "systems": {n: judged(unit, a[unit.unit_id]) for n, a in answers.items() if unit.unit_id in a},
                }
            )
    prompts = {task: system(task) for task in TASKS}  # the in-browser demo builds the same prompt
    return {"systems": list(systems), "prompts": prompts, "sources": sources}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", type=Path, default=Path("data/units"))
    ap.add_argument("--system", action="append", required=True, help="Label=folder")
    ap.add_argument("--out", type=Path, default=Path("site/data.json"))
    args = ap.parse_args()
    systems = {label: Path(folder) for label, folder in (s.split("=", 1) for s in args.system)}
    data = build(args.units, systems)
    args.out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(args.out, len(data["sources"]), "sources")


if __name__ == "__main__":
    main()
