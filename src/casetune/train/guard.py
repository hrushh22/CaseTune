"""Training on a T4 runs in float16, where one oversized number turns a gradient into NaN; one optimizer step with it
makes every weight NaN, and the model then answers "!!!!" (token 0) forever. Mixed precision's loss scaler skips such
steps; this guard is the backstop: it stops training the moment a trainable weight stops being a number, before a
checkpoint is written, so the last checkpoint on disk is still a good one."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def finite(params: Iterable[Any]) -> bool:
    return all(bool(p.isfinite().all()) for p in params)


def nan_guard() -> Any:
    from transformers import TrainerCallback

    class NanGuard(TrainerCallback):  # type: ignore[misc]
        tripped = False

        def on_step_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
            if model is not None and not finite(p for p in model.parameters() if p.requires_grad):
                print(f"STOPPED at step {state.global_step}: the weights became NaN; nothing more is saved", flush=True)
                self.tripped = True
                control.should_training_stop = True
                control.should_save = False
            return control

    return NanGuard()
