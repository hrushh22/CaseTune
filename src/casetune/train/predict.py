"""Greedy predictions from a base model or adapter:

    python -m casetune.train.predict --units DIR --model ID [--adapter DIR] [--shots] --split test-large --out DIR

Writes <out>/<split>.jsonl and resumes where it stopped.

Each answer stops at the end of its JSON list, like a stop sequence: the output is a list and nothing else, so
nothing after it can count. An answer that writes the same item LOOP times in a row is cut off there and stays
invalid, the same as one that reaches the token limit; greedy decoding does not leave that loop, so this only saves
time. Each row records why it stopped: "done", "loop" or "limit".
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from ..gen.build import read
from ..metrics import parse_items
from ..prompt import messages, pick_shots
from .data import chat_render
from .model import load

LOOP = 6


def ends_answer(text: str) -> bool:
    """The text is one whole JSON list of objects."""
    text = text.strip()
    return text.endswith("]") and parse_items(text) is not None


def stuck(text: str) -> bool:
    """The last LOOP complete items are the same item."""
    items = text.split("},{")[:-1]  # the last piece is still being written
    return len(items) >= LOOP and len(set(items[-LOOP:])) == 1


def stopper(tokenizer: Any, start: int) -> Any:
    """Per-sequence stopping for model.generate; .why[row] says which rule stopped a row."""
    import torch
    from transformers import StoppingCriteria

    class Stop(StoppingCriteria):  # type: ignore[misc]
        def __init__(self) -> None:
            self.why: dict[int, str] = {}

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            out = []
            for row, ids in enumerate(input_ids[:, start:]):
                if row in self.why:
                    out.append(True)
                    continue
                if not any(c in tokenizer.decode(ids[-1:]) for c in "]}"):  # only brackets can end either case
                    out.append(False)
                    continue
                text = tokenizer.decode(ids, skip_special_tokens=True)
                reason = "done" if ends_answer(text) else "loop" if stuck(text) else None
                if reason:
                    self.why[row] = reason
                out.append(reason is not None)
            return torch.tensor(out, dtype=torch.bool, device=input_ids.device)

    return Stop()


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
    ap.add_argument("--limit", type=int, help="only the first N sources of each split, and print one raw answer")
    args = ap.parse_args(argv)

    import torch
    from transformers import StoppingCriteriaList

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
        todo = todo[: args.limit]
        with out.open("a") as f:
            for i in range(0, len(todo), args.batch):
                group = todo[i : i + args.batch]
                prompts = [render(messages(u, shots_by_task.get(u.task))) for u in group]
                inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
                    model.device
                )
                start = time.time()
                stop = stopper(tokenizer, inputs["input_ids"].shape[1])
                with torch.inference_mode():
                    ids = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        stopping_criteria=StoppingCriteriaList([stop]),
                    )
                seconds = (time.time() - start) / len(group)
                new = ids[:, inputs["input_ids"].shape[1] :]
                lengths = (new != tokenizer.pad_token_id).sum(dim=1).tolist()  # generated tokens per source
                texts = tokenizer.batch_decode(new, skip_special_tokens=True)
                why = [stop.why.get(r, "limit" if n >= args.max_new else "done") for r, n in enumerate(lengths)]
                for u, text, length, reason in zip(group, texts, lengths, why, strict=True):
                    row = {"unit_id": u.unit_id, "completion": text, "new_tokens": length, "stop": reason}
                    f.write(json.dumps({**row, "batch_seconds": seconds}) + "\n")
                f.flush()
                done_now = min(i + args.batch, len(todo))
                counts = " ".join(f"{k}={why.count(k)}" for k in ("loop", "limit") if k in why)
                print(f"{split}: {done_now}/{len(todo)} longest={max(lengths)} {counts}".rstrip(), flush=True)
                if args.limit and i == 0:
                    raw = tokenizer.decode(new[0])
                    print(f"RAW START {raw[:600]!r}\nRAW END {raw[-300:]!r}", flush=True)


if __name__ == "__main__":
    main()
