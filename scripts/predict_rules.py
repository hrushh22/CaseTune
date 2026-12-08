"""No-model baseline predictions: python scripts/predict_rules.py --system keywords --split test-large"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from casetune.gen.build import read
from casetune.rules import extract, keyword_extract

SYSTEMS = {"rules": extract, "keywords": keyword_extract}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", action="append", required=True)
    ap.add_argument("--units", type=Path, default=Path("data/units"))
    ap.add_argument("--system", choices=list(SYSTEMS), default="rules")
    args = ap.parse_args()
    for split in args.split:
        out = Path("runs") / args.system / f"{split}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for unit in read(args.units / f"{split}.jsonl"):
                start = time.perf_counter()
                completion = json.dumps([i.to_dict() for i in SYSTEMS[args.system](unit)])
                row = {"unit_id": unit.unit_id, "completion": completion, "seconds": time.perf_counter() - start}
                f.write(json.dumps(row) + "\n")
        print(out)


if __name__ == "__main__":
    main()
