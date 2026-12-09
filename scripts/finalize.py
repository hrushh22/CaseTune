"""Publishes a finished training job in one command: checks it, scores it, stores it, gates it, updates the README.

python scripts/finalize.py --job grpo-2b --from /Volumes/DevTools/scratch/casetune-grpo-2b
python scripts/finalize.py --job sft-2b --from /Volumes/DevTools/scratch/casetune-sft-2b --dry-run

Steps: check the downloaded folder; copy its predictions to runs/<job>; publish every split (plus the test-large @12 and
@3 case subsets, as for sft-1.7b); write the test-large error report; add CI floors to evals/gates.json; regenerate
the README tables; rescore everything. `--dry-run` does the checks and scoring and prints what it would write.

Gate floors: for each published score, floor(score - 0.005) to two decimals, so a floor is 0.005 to 0.015 under the
score. This reproduces every sft-1.7b floor. Which metrics are gated is in GATED below.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from casetune.gen.build import read
from casetune.report import GATES, RESULTS, score, subset

JOBS = {  # job folder name -> published system name
    "sft-2b": "sft-1.7b",
    "grpo-2b": "grpo-1.7b",
    "grpo-2b-noground": "grpo-1.7b-noground",
    "sft-4b": "sft-4b",
    "grpo-4b": "grpo-4b",
}
SPLITS = ["dev", "test-seen", "test-large", "contracts-test", "receipts-test"]  # never holdout
SUBSETS = {"test-large": [12, 3]}  # split -> case subsets published too
GATED = {  # split -> metrics with a CI floor
    "test-large": ["grounded_f1", "citation_precision", "json_validity"],
    "test-seen": ["grounded_f1", "json_validity"],
    "contracts-test": ["grounded_f1"],
    "receipts-test": ["grounded_f1"],
    "test-large@12": ["grounded_f1"],
}
REFERENCE = "sft-1.7b"
MARKERS = ("PAUSED", "STOPPED")


def system_for(job: str) -> str:
    if job not in JOBS:
        raise SystemExit(f"unknown job {job!r}; known: {', '.join(JOBS)}")
    return JOBS[job]


def floor(value: float, margin: float = 0.005) -> float:
    """Two-decimal floor of value - margin (the small epsilon keeps 0.845 from rounding down to 0.84 by accident)."""
    return math.floor((value - margin) * 100 + 1e-9) / 100


def floors(scores: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """{split: metrics} -> {split: {metric: floor}} for the gated splits and metrics."""
    return {s: {m: floor(scores[s][m]) for m in ms} for s, ms in GATED.items() if s in scores}


def _bad_numbers(node: Any, path: str = "") -> list[str]:
    found = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("loss", "grad_norm") and (isinstance(v, str) or (isinstance(v, float) and not math.isfinite(v))):
                found.append(f"{path}{k}={v}")
            found += _bad_numbers(v, f"{path}{k}.")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            found += _bad_numbers(v, f"{path}{i}.")
    return found


def check_folder(folder: Path, allow_paused: bool = False) -> list[str]:
    """Why the folder can't be published (empty if it can)."""
    problems = []
    if not (folder / "adapter" / "adapter_model.safetensors").exists():
        problems.append("adapter/adapter_model.safetensors is missing")
    for split in SPLITS:
        path = folder / "predictions" / f"{split}.jsonl"
        if not path.exists():
            problems.append(f"predictions/{split}.jsonl is missing")
            continue
        try:
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except ValueError as e:
            problems.append(f"predictions/{split}.jsonl is not JSON lines: {e}")
            continue
        if not rows or any("unit_id" not in r or "completion" not in r for r in rows):
            problems.append(f"predictions/{split}.jsonl has no rows or rows without unit_id/completion")
    logs = sorted(folder.glob("*_log.json"))
    if not logs:
        problems.append("no training log (*_log.json)")
    for log in logs:
        try:
            bad = _bad_numbers(json.loads(log.read_text(encoding="utf-8")))
        except ValueError as e:
            problems.append(f"{log.name} is not JSON: {e}")
            continue
        if bad:
            problems.append(f"{log.name} has NaN/invalid loss or grad_norm, e.g. {bad[0]}")
    status = folder / "job-status.json"  # written by the job; a resumed job's earlier runs say PAUSED in their logs
    finished = status.exists() and json.loads(status.read_text(encoding="utf-8")).get("finished") is True
    if not (allow_paused or finished):
        for text_log in sorted(folder.glob("*.log")):
            marker = next((m for m in MARKERS if m in text_log.read_text(encoding="utf-8", errors="replace")), None)
            if marker:
                problems.append(f"{text_log.name} contains {marker}: the job did not run to the end")
    return problems


def score_all(system: str, folder: Path, units_dir: Path) -> dict[str, dict[str, Any]]:
    """Scores every split and subset in memory; keys are results folder names (e.g. test-large@12)."""
    out = {}
    for split in SPLITS:
        units = read(units_dir / f"{split}.jsonl")
        rows = [json.loads(line) for line in (folder / "predictions" / f"{split}.jsonl").read_text().splitlines()]
        predictions = {r["unit_id"]: r for r in rows}
        out[split] = score(units, predictions, system)
        for n in SUBSETS.get(split, []):
            out[f"{split}@{n}"] = score(subset(units, n), predictions, system)
    return out


def add_gates(gates_file: Path, system: str, new: dict[str, dict[str, float]]) -> None:
    """Adds or replaces this system's lines, keeping the file's one-line-per-entry layout."""
    gates = json.loads(gates_file.read_text(encoding="utf-8"))
    for split, minimums in new.items():
        gates[f"{split}/{system}"] = minimums
    lines = [f" {json.dumps(k)}: {json.dumps(v)}" for k, v in gates.items()]
    gates_file.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def run(*args: str) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def summary(system: str, scored: dict[str, dict[str, Any]]) -> list[str]:
    lines = [f"grounded F1: {system} vs {REFERENCE} (published)"]
    for split, result in scored.items():
        path = RESULTS / split / f"{REFERENCE}.json"
        ref = json.loads(path.read_text(encoding="utf-8"))["metrics"]["grounded_f1"] if path.exists() else None
        shown = "-" if ref is None else f"{ref:.4f} ({result['metrics']['grounded_f1'] - ref:+.4f})"
        lines.append(f"  {split:16} {result['metrics']['grounded_f1']:.4f}  {REFERENCE}: {shown}")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True, choices=list(JOBS))
    ap.add_argument("--from", dest="folder", type=Path, required=True)
    ap.add_argument("--units", type=Path, default=Path("data/units"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-paused", action="store_true", help="accept a log that has PAUSED/STOPPED (a resumed job)")
    args = ap.parse_args()
    system = system_for(args.job)

    problems = check_folder(args.folder, args.allow_paused)
    if problems:
        print("\n".join(f"REJECTED: {p}" for p in problems))
        return 1
    print(f"{args.folder} passes the checks; {args.job} -> {system}")
    scored = score_all(system, args.folder, args.units)
    new_gates = floors({s: r["metrics"] for s, r in scored.items()})

    runs = Path("runs") / args.job
    publish = ["scripts/publish_predictions.py", "--name", system, "--from", str(runs)]
    if args.dry_run:
        print(f"would copy predictions/*.jsonl and *_log.json to {runs}")
        for split in SPLITS:
            print(
                f"would write {RESULTS / split / (system + '.json')} and results/predictions/{split}/{system}.jsonl.gz"
            )
        for split, ns in SUBSETS.items():
            for n in ns:
                print(f"would write {RESULTS / f'{split}@{n}' / (system + '.json')} and its predictions")
        print(f"would write results/errors/test-large-{system}.json")
        print(f"would set in {GATES}:")
        for split, minimums in new_gates.items():
            print(f"  {split}/{system}: {json.dumps(minimums)}")
        print("would regenerate the README tables and run scripts/rescore.py")
        print("\n".join(summary(system, scored)))
        return 0

    runs.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        shutil.copy(args.folder / "predictions" / f"{split}.jsonl", runs / f"{split}.jsonl")
    for log in args.folder.glob("*_log.json"):
        shutil.copy(log, runs / log.name)
    run(*publish, *[a for s in SPLITS for a in ("--split", s)])
    for split, ns in SUBSETS.items():
        for n in ns:
            run(*publish, "--split", split, "--cases", str(n))
    units, predictions = args.units / "test-large.jsonl", runs / "test-large.jsonl"
    run("-m", "casetune.analysis", "--units", str(units), "--predictions", str(predictions), "--name", system)
    add_gates(GATES, system, new_gates)
    run("scripts/readme_results.py")
    run("scripts/rescore.py")
    print("\n".join(summary(system, scored)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
