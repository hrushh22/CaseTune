"""Leakage and label checks over the built splits; writes results/data_checks.json. Run after the build."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from casetune.gen.build import read
from casetune.leakage import near_duplicates, shared_names
from casetune.metrics import score_unit, summarize

UNITS = Path("data/units")
EVAL = {
    "pi": ["dev", "test-large", "holdout-large"],
    "contracts": ["contracts-dev", "contracts-test", "contracts-holdout"],
    "receipts": ["receipts-dev", "receipts-test"],
}
TRAIN = {"pi": "train", "contracts": "contracts-train", "receipts": "receipts-train"}
CLEARCASE = Path("vendor/ClearCase/backend/cases")


def clearcase_pages() -> list[str]:
    texts = []
    for case in sorted(CLEARCASE.glob("*/case.json")):
        for doc in json.loads(case.read_text(encoding="utf-8"))["documents"]:
            texts += ["\n".join(line["t"] for line in page["lines"]) for page in doc["pages"]]
    return texts


def main() -> None:
    splits = {p.stem: read(p) for p in sorted(UNITS.glob("*.jsonl"))}
    report: dict[str, object] = {}
    for name, units in splits.items():
        total: Counter[str] = Counter()
        for u in units:
            total.update(score_unit(u, json.dumps([i.to_dict() for i in u.gold])))
        report[name] = {
            "sources": len(units),
            "gold_items": sum(len(u.gold) for u in units),
            "empty_share": round(sum(not u.gold for u in units) / len(units), 3),
            "gold_scored_against_itself": round(summarize(total)["grounded_f1"], 4),
        }
    for task, names in EVAL.items():
        train = splits[TRAIN[task]]
        for name in names:
            # receipts and contract boilerplate repeat in real life: report it rather than hide it
            dups = near_duplicates(train, splits[name])
            report[name]["near_duplicate_sources"] = len({d[1] for d in dups})  # type: ignore[index]
            if task == "pi":
                report[name]["names_shared_with_train"] = len(shared_names(train, splits[name]))  # type: ignore[index]
    pages = clearcase_pages()
    train_words = {" ".join(re.findall(r"[a-z]+|\d+", u.text.lower())) for u in splits["train"]}
    report["clearcase_pages_found_in_train"] = sum(
        " ".join(re.findall(r"[a-z]+|\d+", p.lower())) in train_words for p in pages
    )
    Path("results").mkdir(exist_ok=True)
    Path("results/data_checks.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
