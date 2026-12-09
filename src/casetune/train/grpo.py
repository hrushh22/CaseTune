"""GRPO on top of the SFT adapter: python -m casetune.train.grpo --units DIR --model ID --adapter DIR --out DIR

`--ablate grounding` trains with the grounding term removed from the reward.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .. import reward
from .data import chat_render, examples, load_train
from .guard import STOPPED_FOR_TIME, nan_guard, stop_time, time_limit
from .model import float32_adapters, load
from .rewards import COMPONENTS, reward_functions


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ablate", choices=["grounding"])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--prompts", type=int, default=2, help="prompts per step")
    ap.add_argument("--max-completion", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from trl import GRPOConfig, GRPOTrainer

    base, tokenizer = load(args.model)
    base = prepare_model_for_kbit_training(base)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    tokenizer.padding_side = "left"

    units = load_train(args.units, seed=args.seed)
    rows = examples(
        units,
        chat_render(tokenizer),
        lambda s: len(tokenizer(s, add_special_tokens=False).input_ids),
        max_tokens=3072,
        max_completion=args.max_completion - 50,
    )
    by_id = {u.unit_id: u for u in units}
    weights = reward.NO_GROUNDING if args.ablate == "grounding" else reward.WEIGHTS
    batch = args.prompts * args.generations
    guard = nan_guard()
    limit = time_limit(stop_time())  # as in sft.py: pause with a checkpoint before the job's time runs out
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_functions(by_id, weights),
        train_dataset=Dataset.from_list([{"prompt": r["prompt"], "unit_id": r["unit_id"]} for r in rows]),
        args=GRPOConfig(
            output_dir=str(args.out / "checkpoints"),
            max_steps=args.steps,
            learning_rate=args.lr,
            per_device_train_batch_size=batch,
            num_generations=args.generations,
            max_completion_length=args.max_completion,
            temperature=0.8,
            reward_weights=[1.0] + [0.0] * len(COMPONENTS),
            gradient_checkpointing=True,
            fp16=torch.cuda.is_available(),  # as in sft.py: overflowing steps are skipped, not applied
            bf16=False,
            logging_steps=10,
            save_steps=100,
            save_total_limit=2,
            report_to="none",
            seed=args.seed,
        ),
        callbacks=[limit, guard],  # the NaN guard last: it can veto the time limit's save
    )
    float32_adapters(trainer.model)
    resume = any((args.out / "checkpoints").glob("checkpoint-*"))  # continue after a disconnect
    trainer.train(resume_from_checkpoint=resume or None)
    if guard.tripped:
        raise SystemExit("training broke (NaN weights); continue from the last checkpoint")
    log = {"model": args.model, "ablate": args.ablate, "weights": dict(weights), "history": trainer.state.log_history}
    (args.out / "grpo_log.json").write_text(json.dumps(log, indent=1))
    if limit.reached:  # no adapter: a half-trained one must not be mistaken for the finished model
        raise SystemExit(STOPPED_FOR_TIME)
    trainer.save_model(str(args.out / "adapter"))


if __name__ == "__main__":
    main()
