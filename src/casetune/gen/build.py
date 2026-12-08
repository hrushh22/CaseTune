"""Builds the splits deterministically: `python -m casetune.gen.build --out data/units`."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from ..leakage import near_duplicates
from ..schema import Unit
from . import real
from .documents import build_unit
from .world import Pool, make_world


@dataclass(frozen=True)
class Split:
    cases: int
    pool: Pool
    scan_share: float


SPLITS: dict[str, Split] = {
    "train": Split(220, "train", 0.3),
    "dev": Split(20, "unseen", 0.35),  # for choosing checkpoints and settings
    "test-seen": Split(20, "train", 0.35),  # familiar templates, new cases: measures the generalization gap
    "test-large": Split(40, "unseen", 0.35),  # the reporting split
    "holdout-large": Split(40, "unseen", 0.35),  # scored once, at the end
}
# how many sources of each kind a case holds
CASE_MIX = {
    "police": 1,
    "clinical": 3,
    "imaging": 1,
    "bill": 2,
    "coverage": 1,
    "lien": 1,
    "demand": 1,
    "offer": 1,
    "note": 2,
    "call": 1,
    "wage": 1,
    "admin": 1,
    "field": 2,
}


def _rng(*parts: object) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def build_case(split: str, index: int, clinical: list[str] | None = None) -> list[Unit]:
    spec = SPLITS[split]
    case_id = f"{split}-{index:04d}"
    rng = _rng("casetune/1", case_id)
    world = make_world(rng, spec.pool)
    units = []
    kinds = [kind for kind, count in CASE_MIX.items() for _ in range(count)]
    for n, kind in enumerate(kinds, 1):
        prefix = {"communication": "comm", "custom_field": "cf", "note": "note"}.get(
            "communication" if kind in ("offer", "call") else "custom_field" if kind == "field" else kind, "doc"
        )
        page = rng.randint(1, 4) if prefix == "doc" else None
        unit = build_unit(
            world,
            kind,
            rng,
            unit_id=f"{case_id}/{n:02d}-{kind}",
            case_id=case_id,
            split=split,
            source_id=f"{prefix}-{n}",
            page=page,
            clinical=clinical,
        )
        unit.scan = prefix == "doc" and rng.random() < spec.scan_share
        units.append(unit)
    return units


def build_split(split: str, cases: int | None = None, clinical: list[str] | None = None) -> list[Unit]:
    return [u for i in range(cases or SPLITS[split].cases) for u in build_case(split, i, clinical)]


def write(units: list[Unit], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(u.to_dict(), ensure_ascii=False) + "\n")


def read(path: Path) -> list[Unit]:
    with path.open(encoding="utf-8") as f:
        return [Unit.from_dict(json.loads(line)) for line in f]


def without_near_duplicates(train: list[Unit], held_out: list[Unit]) -> list[Unit]:
    """Real documents repeat (the same order, the same boilerplate); such copies leave the training side."""
    copies = {pair[0] for pair in near_duplicates(train, held_out)}
    return [u for u in train if u.unit_id not in copies]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/units"))
    ap.add_argument("--split", action="append", choices=list(SPLITS))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"), help="real datasets, see scripts/fetch_data.py")
    args = ap.parse_args(argv)
    for split in args.split or SPLITS:
        units = build_split(split, clinical=real.clinical_lines(args.raw, SPLITS[split].pool))
        write(units, args.out / f"{split}.jsonl")
        print(f"{split}: {len(units)} sources, {sum(len(u.gold) for u in units)} gold items")
    if not args.split:
        splits = {**real.contracts(args.raw), **real.receipts(args.raw)}
        for task in ("contracts", "receipts"):
            held = [
                u
                for name, units in splits.items()
                if name.startswith(task) and not name.endswith("train")
                for u in units
            ]
            if f"{task}-train" in splits:
                splits[f"{task}-train"] = without_near_duplicates(splits[f"{task}-train"], held)
        for name, units in splits.items():
            write(units, args.out / f"{name}.jsonl")
            print(f"{name}: {len(units)} sources, {sum(len(u.gold) for u in units)} gold items")


if __name__ == "__main__":
    main()
