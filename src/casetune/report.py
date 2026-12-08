"""Scores prediction files and writes the results table. Every published number comes from here.

    python -m casetune.report score --units data/units/test-large.jsonl --predictions runs/rules.jsonl --name rules
    python -m casetune.report table --split test-large
    python -m casetune.report gate

A prediction file has one JSON object per line: {"unit_id", "completion", "seconds"?}.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from .bootstrap import paired_difference
from .gen.build import read
from .metrics import score_unit, summarize
from .schema import Unit

RESULTS = Path("results")
GATES = Path("evals/gates.json")
COLUMNS = ["grounded_f1", "field_f1", "citation_precision", "precision", "recall", "money_exact", "json_validity"]


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def score(units: list[Unit], predictions: dict[str, dict[str, Any]], name: str) -> dict[str, Any]:
    missing = [u.unit_id for u in units if u.unit_id not in predictions]
    if missing:
        raise SystemExit(f"{name}: {len(missing)} sources have no prediction, e.g. {missing[0]}")
    cases: dict[str, Counter[str]] = {}
    for u in units:
        cases.setdefault(u.case_id, Counter()).update(score_unit(u, predictions[u.unit_id]["completion"]))
    total: Counter[str] = Counter()
    for c in cases.values():
        total.update(c)
    seconds = [p["seconds"] for p in predictions.values() if p.get("seconds") is not None]
    return {
        "system": name,
        "split": units[0].split,
        "sources": len(units),
        "cases": len(cases),
        "metrics": {k: round(v, 4) for k, v in summarize(total).items()},
        "latency_p50_s": percentile(seconds, 0.5),
        "latency_p95_s": percentile(seconds, 0.95),
        "case_counts": {k: dict(v) for k, v in sorted(cases.items())},
    }


def subset(units: list[Unit], cases: int) -> list[Unit]:
    """The first N cases, labeled as their own split so that tables never mix different sets of sources."""
    wanted = set(sorted({u.case_id for u in units})[:cases])
    return [replace(u, split=f"{u.split}@{cases}") for u in units if u.case_id in wanted]


def load_results(split: str, folder: Path = RESULTS) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((folder / split).glob("*.json"))]


def table(results: list[dict[str, Any]], compare_to: str | None = None) -> str:
    """A Markdown table, best first; with `compare_to`, intervals of (system - compare_to) on grounded F1."""
    rows = sorted(results, key=lambda r: -r["metrics"]["grounded_f1"])
    header = ["system", *COLUMNS]
    base = next((r for r in results if r["system"] == compare_to), None)
    if base:
        header.append(f"grounded F1 vs {compare_to} (95% CI)")
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        money = any(c.get("gold_money") for c in r["case_counts"].values())  # contracts and receipts have none
        cells = [r["system"]]
        cells += ["n/a" if c == "money_exact" and not money else f"{r['metrics'][c]:.3f}" for c in COLUMNS]
        if base:
            if r is base:
                cells.append("-")
            else:
                counts = [{k: Counter(v) for k, v in x["case_counts"].items()} for x in (r, base)]
                d = paired_difference(counts[0], counts[1], "grounded_f1")
                cells.append(f"{d.difference:+.3f} [{d.low:+.3f}, {d.high:+.3f}]")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def gate(gates: dict[str, Any], folder: Path = RESULTS) -> list[str]:
    """Failures of the thresholds in gates.json: {"<split>/<system>": {"<metric>": minimum}}."""
    failures = []
    for target, minimums in gates.items():
        if target.startswith("_"):
            continue
        path = folder / f"{target}.json"
        if not path.exists():
            failures.append(f"{target}: no result file")
            continue
        metrics = json.loads(path.read_text())["metrics"]
        failures += [f"{target}: {m} {metrics[m]} < {low}" for m, low in minimums.items() if metrics[m] < low]
    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["score", "table", "gate"])
    ap.add_argument("--units", type=Path)
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--split")
    ap.add_argument("--compare-to")
    ap.add_argument("--cases", type=int, help="score only the first N cases (for systems run on a subset)")
    args = ap.parse_args(argv)
    if args.command == "score":
        units = read(args.units)
        if args.cases:
            units = subset(units, args.cases)
        predictions = {p["unit_id"]: p for p in map(json.loads, args.predictions.read_text().splitlines())}
        result = score(units, predictions, args.name)
        out = RESULTS / result["split"] / f"{args.name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1) + "\n")
        print(out, result["metrics"])
    elif args.command == "table":
        text = table(load_results(args.split), args.compare_to)
        (RESULTS / f"{args.split}.md").write_text(text)
        print(text)
    else:
        failures = gate(json.loads(GATES.read_text()))
        print("\n".join(failures) or "all gates pass")
        return int(bool(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
