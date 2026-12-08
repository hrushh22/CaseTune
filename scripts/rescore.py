"""CI's eval gate: scores the committed predictions again and compares with the committed results.

    python scripts/rescore.py

A change to the scorer, the data or a prediction file that moves a published number fails here.
"""

from __future__ import annotations

import gzip
import json
import sys
import tarfile
import tempfile
from pathlib import Path

from casetune.gen.build import read
from casetune.report import GATES, RESULTS, gate, score, subset

ARCHIVE = Path("dataset/units.tar.xz")


def check(units_dir: Path, results: Path = RESULTS) -> list[str]:
    failures = []
    files = sorted((results / "predictions").glob("*/*.jsonl.gz"))
    for path in files:
        split, name = path.parent.name, path.name.removesuffix(".jsonl.gz")
        base, _, cases = split.partition("@")
        units = read(units_dir / f"{base}.jsonl")
        if cases:
            units = subset(units, int(cases))
        with gzip.open(path, "rt", encoding="utf-8") as f:
            predictions = {p["unit_id"]: p for p in map(json.loads, f)}
        published = json.loads((results / split / f"{name}.json").read_text(encoding="utf-8"))
        fresh = score(units, predictions, name)
        if fresh["metrics"] != published["metrics"]:
            failures.append(f"{split}/{name}: published {published['metrics']} but scored {fresh['metrics']}")
    print(f"rescored {len(files)} prediction files")
    return failures


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(ARCHIVE) as archive:
            archive.extractall(tmp, filter="data")
        units_dir = next(Path(tmp).rglob("test-large.jsonl")).parent
        failures = check(units_dir) + gate(json.loads(GATES.read_text(encoding="utf-8")))
    print("\n".join(failures) or "all checks pass")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
