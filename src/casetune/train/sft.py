"""QLoRA supervised fine-tuning: python -m casetune.train.sft --units DIR --model ID --out DIR"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .data import chat_render, examples, load_train
from .guard import STOPPED_FOR_TIME, nan_guard, time_limit
from .model import float32_adapters, load, lora_config


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--units", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accumulate", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = load(args.model)
    rows = examples(
        load_train(args.units, seed=args.seed),
        chat_render(tokenizer),
        lambda s: len(tokenizer(s, add_special_tokens=False).input_ids),
    )
    print(f"{len(rows)} training examples", flush=True)
    guard = nan_guard()
    stop_at = os.environ.get("CASETUNE_STOP_AT")  # set by a Kaggle job that must end before its time runs out
    limit = time_limit(float(stop_at) if stop_at else None)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        peft_config=lora_config(),
        train_dataset=Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows]),
        args=SFTConfig(
            output_dir=str(args.out / "checkpoints"),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.accumulate,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=50,
            max_length=3072,
            gradient_checkpointing=True,
            fp16=torch.cuda.is_available(),  # mixed precision: its loss scaler skips a step whose gradient overflows
            bf16=False,
            logging_steps=20,
            save_steps=200,
            save_total_limit=2,
            report_to="none",
            seed=args.seed,
        ),
        callbacks=[limit, guard],  # the NaN guard last: it can veto the time limit's save
    )
    float32_adapters(trainer.model)
    resume = any((args.out / "checkpoints").glob("checkpoint-*"))  # continue after a disconnect
    result = trainer.train(resume_from_checkpoint=resume or None)
    if guard.tripped:
        raise SystemExit("training broke (NaN weights); continue from the last checkpoint")
    log = {"model": args.model, "examples": len(rows), "metrics": result.metrics, "history": trainer.state.log_history}
    (args.out / "sft_log.json").write_text(json.dumps(log, indent=1))
    if limit.reached:  # no adapter: a half-trained one must not be mistaken for the finished model
        raise SystemExit(STOPPED_FOR_TIME)
    trainer.save_model(str(args.out / "adapter"))


if __name__ == "__main__":
    main()
