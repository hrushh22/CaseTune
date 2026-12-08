"""Scores one system's prediction files and stores them compressed next to the results, so CI can rescore them.

python scripts/publish_predictions.py --name sft-1.7b --from runs/sft-2b --split dev --split test-large
python scripts/publish_predictions.py --name qwen3.8-27b --from runs/api-qwen3.8-27b --split test-large --cases 12
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from casetune.gen.build import read
from casetune.report import RESULTS, score, subset


def publish(name: str, units_file: Path, predictions_file: Path, cases: int | None, results: Path = RESULTS) -> Path:
    units = read(units_file)
    if cases:
        units = subset(units, cases)
    rows = [json.loads(line) for line in predictions_file.read_text(encoding="utf-8").splitlines()]
    result = score(units, {r["unit_id"]: r for r in rows}, name)
    out = results / result["split"] / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    stored = results / "predictions" / result["split"] / f"{name}.jsonl.gz"
    stored.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(rows, key=lambda r: str(r["unit_id"])))
    stored.write_bytes(gzip.compress(text.encode(), mtime=0))
    print(out, result["metrics"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--from", dest="folder", type=Path, required=True)
    ap.add_argument("--split", action="append", required=True)
    ap.add_argument("--units", type=Path, default=Path("data/units"))
    ap.add_argument("--cases", type=int)
    args = ap.parse_args()
    for split in args.split:
        publish(args.name, args.units / f"{split}.jsonl", args.folder / f"{split}.jsonl", args.cases)


if __name__ == "__main__":
    main()
