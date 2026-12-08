"""Scores the holdout splits ONCE. A lock file records the run; a second attempt is refused.

    python scripts/score_holdout.py --system sft=runs/sft.jsonl --system grpo=runs/grpo.jsonl

All systems must be given in the same call.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from casetune.gen.build import read
from casetune.report import score, table


def main(argv: list[str] | None = None, root: Path = Path(".")) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", type=Path, default=Path("data/units/holdout-large.jsonl"))
    ap.add_argument("--system", action="append", required=True, help="name=predictions.jsonl")
    ap.add_argument("--compare-to")
    args = ap.parse_args(argv)
    lock = root / "results" / "holdout-large" / "LOCK.json"
    if lock.exists():
        raise SystemExit(f"the holdout was already scored: {lock.read_text()}")
    units = read(args.units)
    results = []
    for spec in args.system:
        name, path = spec.split("=", 1)
        rows = map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())
        results.append(score(units, {r["unit_id"]: r for r in rows}, name))
    lock.parent.mkdir(parents=True, exist_ok=True)
    for result in results:
        (lock.parent / f"{result['system']}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    stamp = {
        "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "systems": [r["system"] for r in results],
    }
    lock.write_text(json.dumps(stamp) + "\n", encoding="utf-8")
    (root / "results" / "holdout-large.md").write_text(table(results, args.compare_to), encoding="utf-8")
    print(table(results, args.compare_to))


if __name__ == "__main__":
    main()
