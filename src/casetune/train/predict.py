"""Greedy predictions from a base model or adapter:

    python -m casetune.train.predict --units DIR --model ID [--adapter DIR] [--shots] --split test-large --out DIR

Writes <out>/<split>.jsonl and resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..gen.build import read
from ..prompt import messages, pick_shots
from .data import chat_render
from .model import load


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--shots", action="store_true", help="three fixed examples from the task's training split")
    ap.add_argument("--split", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=1200)
    args = ap.parse_args(argv)

    import torch

    model, tokenizer = load(args.model, args.adapter)
    model.eval()
    tokenizer.padding_side = "left"
    render = chat_render(tokenizer)
    args.out.mkdir(parents=True, exist_ok=True)
    shots_by_task = {}
    if args.shots:
        for task, name in (("pi", "train"), ("contracts", "contracts-train"), ("receipts", "receipts-train")):
            shots_by_task[task] = pick_shots(read(args.units / f"{name}.jsonl"))

    for split in args.split:
        out = args.out / f"{split}.jsonl"
        done = set()
        if out.exists():
            done = {json.loads(line)["unit_id"] for line in out.read_text().splitlines()}
        todo = [u for u in read(args.units / f"{split}.jsonl") if u.unit_id not in done]
        todo.sort(key=lambda u: len(u.text))  # similar lengths batch well
        with out.open("a") as f:
            for i in range(0, len(todo), args.batch):
                group = todo[i : i + args.batch]
                prompts = [render(messages(u, shots_by_task.get(u.task))) for u in group]
                inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
                    model.device
                )
                start = time.time()
                with torch.inference_mode():
                    ids = model.generate(
                        **inputs, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tokenizer.pad_token_id
                    )
                seconds = (time.time() - start) / len(group)
                new = ids[:, inputs["input_ids"].shape[1] :]
                for u, text in zip(group, tokenizer.batch_decode(new, skip_special_tokens=True), strict=True):
                    f.write(json.dumps({"unit_id": u.unit_id, "completion": text, "batch_seconds": seconds}) + "\n")
                f.flush()
                print(f"{split}: {min(i + args.batch, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
