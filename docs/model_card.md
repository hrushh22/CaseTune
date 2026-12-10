---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
library_name: peft
pipeline_tag: text-generation
language: [en]
tags: [information-extraction, citations, grounding, legal, qlora, grpo]
---

# CaseTune: Qwen3-1.7B + SFT + GRPO

Reads one source from a personal-injury case file (a document page, note, email or form field), or one page of a contract, or one receipt, and returns the facts it states as a JSON list. Every fact carries the exact words that state it, so a reviewer can check it on the page. It is the extraction step of [ClearCase](https://github.com/hrushh22/ClearCase), small enough to run on a firm's own hardware.

LoRA adapter for [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B). Training code, data generator, evaluation and decisions: [https://github.com/hrushh22/CaseTune](https://github.com/hrushh22/CaseTune).

## Results

**Grounded F1** counts a fact only if its value is right *and* its quote, found on the cited source, states it. Intervals are paired bootstrap over cases (10,000 resamples), on the same sources.

| Split | Grounded F1 | Citation precision | Valid JSON | vs untrained 4B (95% CI) | vs its SFT start (95% CI) |
|---|---|---|---|---|---|
| Case sources, seen templates | 0.988 | 1.000 | 1.000 | +0.401 [+0.376, +0.426] | -0.001 [-0.004, +0.000] |
| Case sources, unseen templates | 0.847 | 1.000 | 0.994 | +0.300 [+0.278, +0.322] | +0.010 [+0.004, +0.016] |
| Real contracts | 0.756 | 0.987 | 0.998 | +0.613 [+0.576, +0.648] | +0.127 [+0.098, +0.157] |
| Real receipts | 0.914 | 1.000 | 1.000 | +0.146 [+0.107, +0.188] | -0.002 [-0.014, +0.007] |

Unseen templates are document layouts the model never saw in training. Real contracts and receipts are public datasets (see the [data card](https://github.com/hrushh22/CaseTune/blob/main/docs/data_card.md)).

## Use

The prompt must be the one it was trained with, from `casetune.prompt`, with thinking turned off. The answer is a JSON list of `{field, value, quote, source_id, page}`.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from casetune.prompt import request  # pip install git+https://github.com/hrushh22/CaseTune

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B"), "hmehta9911/casetune-qwen3-1.7b")
msgs = request("pi", page_text, source_id="doc-3", page=2)  # or "contracts", "receipts"
prompt = tokenizer.apply_chat_template(
    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
ids = tokenizer(prompt, return_tensors="pt").input_ids
new = model.generate(ids, max_new_tokens=1200)[0, ids.shape[1] :]
answer = tokenizer.decode(new, skip_special_tokens=True)
```

A Q4_K_M GGUF for llama.cpp (1.1 GB) is built by the serving job; neither it nor the adapter is published yet.

## Training

Supervised fine-tuning with QLoRA on generated case files, then GRPO with a reward a program checks: valid JSON, right values, quotes that are on the page and state the value, and penalties for invented fields, long quotes and duplicates. Free GPUs only (Kaggle and Lightning T4). Details, including what did not work, are in [decisions.md](https://github.com/hrushh22/CaseTune/blob/main/decisions.md).

## Limits

- Trained on generated case files, so wording and layouts outside that range can fail. The unseen-template results show how much.
- English only. Scanned pages go through OCR first, and OCR errors reach the quotes.
- It extracts what a source states. It does not judge a case, and its output is not legal advice.
