"""Writes a model card (the README of a Hugging Face model repo) from results/, so no number on it is typed by hand.

    python scripts/model_card.py --name grpo-4b --model Qwen/Qwen3-4B --repo user/casetune-qwen3-4b \
        --out runs/grpo-4b/README.md

The card compares the model with the untrained base model and, for a GRPO model, with its SFT starting point, on the
same sources, with paired bootstrap intervals over cases.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from readme_results import SPLITS, SYSTEMS, load  # noqa: E402

from casetune.bootstrap import paired_difference  # noqa: E402

REPO = "https://github.com/hrushh22/CaseTune"
BASELINE = "qwen3-4b-fewshot"
METRICS = {"grounded_f1": "Grounded F1", "citation_precision": "Citation precision", "json_validity": "Valid JSON"}


def versus(name: str, other: str, split: str) -> str:
    a, b = load(split, name), load(split, other)
    if not a or not b or a["case_counts"].keys() != b["case_counts"].keys():
        return "—"
    counts = [{k: Counter(v) for k, v in x["case_counts"].items()} for x in (a, b)]
    d = paired_difference(counts[0], counts[1], "grounded_f1")
    return f"{d.difference:+.3f} [{d.low:+.3f}, {d.high:+.3f}]"


def results(name: str) -> list[str]:
    start = name.replace("grpo-", "sft-") if name.startswith("grpo-") else None
    head = ["Split", *METRICS.values(), "vs untrained 4B (95% CI)"]
    if start:
        head.append("vs its SFT start (95% CI)")
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for split, label in SPLITS.items():
        r = load(split, name)
        if not r:
            continue
        cells = [label, *(f"{r['metrics'][m]:.3f}" for m in METRICS), versus(name, BASELINE, split)]
        if start:
            cells.append(versus(name, start, split))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def card(name: str, model: str, repo: str) -> str:
    label = SYSTEMS.get(name, name)
    gguf = f"{repo}-GGUF"
    return "\n".join(
        [
            "---",
            "license: apache-2.0",
            f"base_model: {model}",
            "library_name: peft",
            "pipeline_tag: text-generation",
            "language: [en]",
            "tags: [information-extraction, citations, grounding, legal, qlora, grpo]",
            "---",
            "",
            f"# CaseTune: {label}",
            "",
            "Reads one source from a personal-injury case file (a document page, note, email or form field), or one "
            "page of a contract, or one receipt, and returns the facts it states as a JSON list. Every fact carries "
            "the exact words that state it, so a reviewer can check it on the page. It is the extraction step of "
            "[ClearCase](https://github.com/hrushh22/ClearCase), small enough to run on a firm's own hardware.",
            "",
            f"LoRA adapter for [{model}](https://huggingface.co/{model}). Training code, data generator, evaluation "
            f"and decisions: [{REPO}]({REPO}).",
            "",
            "## Results",
            "",
            "**Grounded F1** counts a fact only if its value is right *and* its quote, found on the cited source, "
            "states it. Intervals are paired bootstrap over cases (10,000 resamples), on the same sources.",
            "",
            *results(name),
            "",
            f"Unseen templates are document layouts the model never saw in training. Real contracts and receipts are "
            f"public datasets (see the [data card]({REPO}/blob/main/docs/data_card.md)).",
            "",
            "## Use",
            "",
            "The prompt must be the one it was trained with, from `casetune.prompt`, with thinking turned off. "
            "The answer is a JSON list of `{field, value, quote, source_id, page}`.",
            "",
            "```python",
            "from peft import PeftModel",
            "from transformers import AutoModelForCausalLM, AutoTokenizer",
            "from casetune.prompt import request  # pip install git+" + REPO,
            "",
            f'tokenizer = AutoTokenizer.from_pretrained("{model}")',
            f'model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("{model}"), "{repo}")',
            'msgs = request("pi", page_text, source_id="doc-3", page=2)  # or "contracts", "receipts"',
            "prompt = tokenizer.apply_chat_template(",
            "    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False",
            ")",
            'ids = tokenizer(prompt, return_tensors="pt").input_ids',
            "new = model.generate(ids, max_new_tokens=1200)[0, ids.shape[1] :]",
            "answer = tokenizer.decode(new, skip_special_tokens=True)",
            "```",
            "",
            f"A 4-bit GGUF for llama.cpp is at [{gguf}](https://huggingface.co/{gguf}).",
            "",
            "## Training",
            "",
            "Supervised fine-tuning with QLoRA on generated case files, then GRPO with a reward a program checks: "
            "valid JSON, right values, quotes that are on the page and state the value, and penalties for invented "
            "fields, long quotes and duplicates. Free GPUs only (Kaggle and Lightning T4). Details, including what did "
            f"not work, are in [decisions.md]({REPO}/blob/main/decisions.md).",
            "",
            "## Limits",
            "",
            "- Trained on generated case files, so wording and layouts outside that range can fail. The "
            "unseen-template results show how much.",
            "- English only. Scanned pages go through OCR first, and OCR errors reach the quotes.",
            "- It extracts what a source states. It does not judge a case, and its output is not legal advice.",
            "",
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="result file name, e.g. grpo-4b")
    ap.add_argument("--model", required=True, help="base model id")
    ap.add_argument("--repo", required=True, help="Hugging Face repo id, e.g. user/casetune-qwen3-4b")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(card(args.name, args.model, args.repo), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
