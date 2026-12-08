"""Writes the README's results tables from results/, so no number there is typed by hand.

python scripts/readme_results.py          # update README.md
python scripts/readme_results.py --check  # CI: fail if README.md is out of date
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from casetune.bootstrap import paired_difference

README, RESULTS = Path("README.md"), Path("results")
START, END = "<!-- results:start -->", "<!-- results:end -->"
SYSTEMS = {  # file name -> label, in table order; a system appears once it has a result file
    "rules": "ClearCase rules",
    "keywords": "Keyword rules",
    "qwen3-4b-fewshot": "Qwen3-4B, 3 examples, untrained",
    "sft-1.7b": "Qwen3-1.7B + SFT",
    "grpo-1.7b": "Qwen3-1.7B + SFT + GRPO",
    "grpo-1.7b-noground": "Qwen3-1.7B + GRPO without the grounding reward",
    "sft-4b": "Qwen3-4B + SFT",
    "grpo-4b": "Qwen3-4B + SFT + GRPO",
    "qwen3.8-27b": "Qwen3.8-27B (hosted), 3 examples",
    "gpt-oss-120b": "gpt-oss-120b (hosted), 3 examples",
}
SPLITS = {
    "test-seen": "Case sources, seen templates",
    "test-large": "Case sources, unseen templates",
    "contracts-test": "Real contracts",
    "receipts-test": "Real receipts",
}


def load(split: str, name: str) -> dict | None:
    path = RESULTS / split / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main_table() -> list[str]:
    lines = ["| System | " + " | ".join(SPLITS.values()) + " |", "|---|" + "---|" * len(SPLITS)]
    for name, label in SYSTEMS.items():
        found = [load(split, name) for split in SPLITS]
        if any(found):
            cells = [f"{r['metrics']['grounded_f1']:.3f}" if r else "—" for r in found]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def subset_table(split: str, baseline: str = "qwen3-4b-fewshot") -> list[str]:
    base = load(split, baseline)
    results = {name: load(split, name) for name in SYSTEMS}
    if not base or not any(results.values()):
        return []
    lines = ["| System | Grounded F1 | Difference from the untrained 4B (95% CI) |", "|---|---|---|"]
    for name, result in results.items():
        if not result:
            continue
        interval = "—"
        if name != baseline:
            counts = [{k: Counter(v) for k, v in x["case_counts"].items()} for x in (result, base)]
            d = paired_difference(counts[0], counts[1], "grounded_f1")
            interval = f"{d.difference:+.3f} [{d.low:+.3f}, {d.high:+.3f}]"
        lines.append(f"| {SYSTEMS[name]} | {result['metrics']['grounded_f1']:.3f} | {interval} |")
    return lines


def render() -> str:
    parts = [
        "**Grounded field F1** (higher is better): a fact counts only if its value is right *and* its quote, found on "
        "the cited source, states it.",
        "",
        *main_table(),
        "",
        "Hosted models run on free quotas, so they were scored on fewer cases. All rows below use the same 12 unseen "
        "cases (216 sources):",
        "",
        *subset_table("test-large@12"),
    ]
    return "\n".join(parts).rstrip() + "\n"


def updated(text: str) -> str:
    head, rest = text.split(START, 1)
    return f"{head}{START}\n{render()}{END}{rest.split(END, 1)[1]}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = README.read_text(encoding="utf-8")
    new = updated(text)
    if args.check:
        print("README is current" if new == text else "README is out of date: run scripts/readme_results.py")
        return int(new != text)
    README.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
