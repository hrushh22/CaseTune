"""Training examples as plain prompt/completion strings."""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..gen.build import read
from ..prompt import answer, messages
from ..schema import Unit

TRAIN_FILES = ("train", "contracts-train", "receipts-train")
END = "<|im_end|>"  # the chat end token; the trainer adds nothing after it

Render = Callable[[list[dict[str, str]]], str]


def chat_render(tokenizer: Any) -> Render:
    def render(msgs: list[dict[str, str]]) -> str:
        text: str = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return text

    return render


def load_train(folder: Path, files: tuple[str, ...] = TRAIN_FILES, seed: int = 0) -> list[Unit]:
    units = [u for name in files for u in read(folder / f"{name}.jsonl")]
    random.Random(seed).shuffle(units)
    return units


def examples(
    units: list[Unit], render: Render, count: Callable[[str], int], max_tokens: int = 3072, max_completion: int = 1200
) -> list[dict[str, str]]:
    """{unit_id, prompt, completion}; sources too long to fit are skipped, never truncated."""
    out = []
    for u in units:
        prompt, completion = render(messages(u)), answer(u) + END
        n = count(completion)
        if n <= max_completion and count(prompt) + n <= max_tokens:
            out.append({"unit_id": u.unit_id, "prompt": prompt, "completion": completion})
    return out
