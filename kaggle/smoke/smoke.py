"""GPU smoke test: for each candidate base model, one SFT step, one GRPO step and a vLLM generation.

Runs on a Kaggle T4 and writes /kaggle/working/smoke.json. Each check runs in its own process so that one
failure or leftover GPU memory cannot affect the next.
"""

import json
import os
import subprocess
import sys
import time
import traceback

MODELS = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"]
TRAIN_PACKAGES = ["trl==1.19.0", "transformers==5.27.0", "peft==0.22.0", "bitsandbytes==0.50.2", "accelerate"]
OUT = "/kaggle/working/smoke.json"
VLLM_ENV = "/tmp/vllm"


def sh(cmd: list[str], timeout: int = 1800) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def train_check(model_id: str) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=quant, dtype=torch.float16, device_map={"": 0}
    )
    lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
    page = "Date of Incident: 2025-03-26. The collision happened at about 6:55 pm. " * 20
    user = {"role": "user", "content": "Extract the incident date as JSON.\n" + page}
    answer = {"role": "assistant", "content": '[{"field":"incident_date","value":"2025-03-26"}]'}
    out: dict = {"model_class": type(model).__name__}

    start = time.time()
    sft = SFTTrainer(
        model=model,
        processing_class=tok,
        peft_config=lora,
        train_dataset=Dataset.from_list([{"messages": [user, answer]}] * 8),
        args=SFTConfig(
            output_dir="/tmp/sft",
            max_steps=1,
            per_device_train_batch_size=2,
            report_to="none",
            save_strategy="no",
            gradient_checkpointing=True,
            fp16=False,
            bf16=False,
        ),
    )
    out["sft_loss"] = round(sft.train().training_loss, 4)
    out["sft_seconds"] = round(time.time() - start, 1)

    def reward(completions, **kwargs):  # noqa: ANN001, ANN003
        return [float("[" in c[0]["content"]) for c in completions]

    start = time.time()
    grpo = GRPOTrainer(
        model=sft.model,
        processing_class=tok,
        reward_funcs=reward,
        train_dataset=Dataset.from_list([{"prompt": [user]}] * 8),
        args=GRPOConfig(
            output_dir="/tmp/grpo",
            max_steps=1,
            per_device_train_batch_size=4,
            num_generations=4,
            max_completion_length=64,
            report_to="none",
            save_strategy="no",
            gradient_checkpointing=True,
            fp16=False,
            bf16=False,
        ),
    )
    grpo.train()
    out["grpo_seconds"] = round(time.time() - start, 1)
    out["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return out


def vllm_check(model_id: str) -> dict:
    from vllm import LLM, SamplingParams

    start = time.time()
    llm = LLM(
        model=model_id,
        dtype="float16",
        max_model_len=2048,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    out = llm.generate(["Date of Incident: 2025-03-26. The incident date is"], SamplingParams(max_tokens=16))
    return {"seconds": round(time.time() - start, 1), "text": out[0].outputs[0].text[:80]}


def run_child(python: str, kind: str, model_id: str) -> dict:
    try:
        p = sh([python, os.path.abspath(sys.argv[0]), kind, model_id])
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout"}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"ok": False, "error": (p.stderr or p.stdout)[-1500:]}


def main() -> None:
    results: dict = {"gpu": sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).stdout.strip()}
    script = "/tmp/smoke_child.py"
    with open(script, "w") as f, open(__file__) as src:
        f.write(src.read())
    sys.argv[0] = script

    def save() -> None:
        with open(OUT, "w") as f:
            json.dump(results, f, indent=1)
        print(json.dumps(results, indent=1), flush=True)

    p = sh([sys.executable, "-m", "pip", "install", "-q", *TRAIN_PACKAGES])
    results["train_install"] = "ok" if p.returncode == 0 else p.stderr[-1500:]
    for model_id in MODELS:
        results.setdefault(model_id, {})["train"] = run_child(sys.executable, "train", model_id)
        save()

    # vLLM pins its own torch, so it gets its own environment.
    sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    sh([sys.executable, "-m", "uv", "venv", VLLM_ENV, "--python", sys.executable])
    p = sh([sys.executable, "-m", "uv", "pip", "install", "--python", f"{VLLM_ENV}/bin/python", "vllm==0.34.0"])
    results["vllm_install"] = "ok" if p.returncode == 0 else p.stderr[-1500:]
    save()
    if p.returncode == 0:
        for model_id in MODELS:
            results[model_id]["vllm"] = run_child(f"{VLLM_ENV}/bin/python", "vllm", model_id)
            save()


if __name__ == "__main__":
    if len(sys.argv) == 3:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        try:
            check = train_check if sys.argv[1] == "train" else vllm_check
            print("RESULT " + json.dumps({"ok": True, **check(sys.argv[2])}), flush=True)
        except Exception:
            print("RESULT " + json.dumps({"ok": False, "error": traceback.format_exc()[-1500:]}), flush=True)
    else:
        main()
