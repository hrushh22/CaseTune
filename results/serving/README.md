# Serving results

- `grpo-1.7b-fp16.json`, `grpo-1.7b-4bit.json`: vLLM 0.35.0 on a Tesla T4, concurrency 1, 4 and 16, 144 requests each, plus the metrics of the served model on test-large. Dollars per case assume $0.35 per GPU hour.
- `grpo-1.7b-*-test-large.jsonl.gz`: the served predictions behind those metrics (they score to the same numbers as the JSON). They are kept here, not under `results/predictions/`, so they are not extra systems in the results tables.
- GGUF: Q4_K_M of the GRPO 1.7B model, 1,107,408,736 bytes (1.1 GB), made with llama.cpp. The file is not stored in the repository.
