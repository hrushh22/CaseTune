"""Hosted-model baseline on a fixed subset of cases (optional; needs GROQ_API_KEY the first time).

    python scripts/predict_api.py --split test-large --cases 12

Responses are cached in results/cache, so the repository reproduces these numbers without a key. The run stops
cleanly at a daily limit and continues from the cache next time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from casetune.api import Client, QuotaExhausted
from casetune.gen.build import read
from casetune.prompt import pick_shots

TRAIN = {"pi": "train", "contracts": "contracts-train", "receipts": "receipts-train"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test-large")
    ap.add_argument("--cases", type=int, default=12)
    ap.add_argument("--units", type=Path, default=Path("data/units"))
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--base-url", default="https://api.groq.com/openai/v1")
    ap.add_argument("--min-interval", type=float, default=14.0, help="seconds between calls (free-tier tokens/min)")
    ap.add_argument("--effort", default="none", help="reasoning_effort sent to the server")
    args = ap.parse_args()

    units = read(args.units / f"{args.split}.jsonl")
    wanted = set(sorted({u.case_id for u in units})[: args.cases])
    units = [u for u in units if u.case_id in wanted]
    shots = pick_shots(read(args.units / f"{TRAIN[units[0].task]}.jsonl"))
    name = args.model.split("/")[-1]
    client = Client(
        args.base_url,
        args.model,
        Path("results/cache") / name,
        key_env="GROQ_API_KEY",
        min_interval=args.min_interval,
        extra={"reasoning_effort": args.effort},
    )
    out = Path("runs") / f"api-{name}" / f"{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for n, unit in enumerate(units, 1):
            result = client.complete(unit, shots)
            rows.append({"unit_id": unit.unit_id, **result})
            if n % 20 == 0:
                print(f"{n}/{len(units)}", flush=True)
    except QuotaExhausted as e:
        print(f"daily limit reached after {len(rows)}/{len(units)}: {e}")
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)}/{len(units)} written to {out}")


if __name__ == "__main__":
    main()
