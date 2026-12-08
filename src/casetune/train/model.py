"""Loading a base model in 4-bit for a 16 GB GPU (T4 has no bfloat16)."""

from __future__ import annotations

from typing import Any


def load(model_id: str, adapter: str | None = None, four_bit: bool = True) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    gpu = torch.cuda.is_available()  # without one (smoke tests) everything runs on the CPU in float32
    kwargs: dict[str, Any] = {"dtype": torch.float16 if gpu else torch.float32, "attn_implementation": "sdpa"}
    if gpu:
        kwargs["device_map"] = {"": 0}
    if four_bit and gpu:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        from .guard import finite

        if not finite(p for name, p in model.named_parameters() if "lora_" in name):
            raise ValueError(f"{adapter} has NaN weights: its training broke, so it would only answer '!!!!'")
    return model, tokenizer


def float32_adapters(model: Any) -> None:
    """TRL stores a 4-bit model's LoRA weights in bfloat16 (the QLoRA paper's choice, for GPUs that have it). A T4 has
    none, and float16 mixed precision keeps its weights in float32 for the loss scaler, so cast them back."""
    import torch

    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()


def lora_config(rank: int = 16) -> Any:
    from peft import LoraConfig

    return LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"
    )
