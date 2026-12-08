# Decisions

Each entry: options, choice, why, and what would change it.

## 1. A separate ML repository, with ClearCase as a submodule
- **Options:** copy the whole ClearCase app into this repo; or keep this repo to the ML work and pin ClearCase.
- **Choice:** pin ClearCase at `vendor/ClearCase`; app changes go to ClearCase as a pull request.
- **Why:** one product repo and one model repo, with no duplicated app to drift apart.
- **Would change if:** the training work needed deep changes to the app itself.

## 2. Grounded field F1 as the primary metric
- **Options:** citation precision; value F1; both combined.
- **Choice:** a field counts only if the value is right and the quote is on the cited source.
- **Why:** citation precision alone can be gamed by quoting little, and may already be near its ceiling after SFT.
- **Would change if:** never after training starts; it is fixed up front.

## 3. Harder, larger test sets alongside the frozen ones
- **Options:** report on the existing 6-case test split; or add larger splits built from unseen templates.
- **Choice:** keep the old splits frozen and add `test-large` and `holdout-large`; bootstrap by case.
- **Why:** 6 cases give intervals too wide to claim anything, and the rules pipeline already scores at the ceiling on
  several measures there.
- **Would change if:** the headroom check shows the old splits already separate the systems.

## 4. An own generator instead of ClearCase's case labels
- **Options:** train on ClearCase's `gold.json`; write a generator that labels every value it writes.
- **Choice:** own generator.
- **Why:** ClearCase's gold lists only a case's key facts. Training on it would punish correct extractions that are
  simply not listed.
- **Would change if:** exhaustive per-page labels of real case files became available.

## 5. Two real datasets next to the synthetic task
- **Options:** synthetic only; add public legal and document datasets.
- **Choice:** add CUAD (contracts) and CORD (receipts), reported separately; use MTSamples findings as page text.
- **Why:** results on generated data alone invite the question "does it hold on real documents?".
- **Would change if:** mixing tasks hurts the case-source score; then train per task and say so.

## 6. When a quote counts as grounding
- **Options:** the quote appears on the page; or it also has to state the value.
- **Choice:** both, with quotes capped at 40 words.
- **Why:** otherwise any real sentence would ground any claim.
- **Would change if:** never after training starts.

## 7. Qwen3 1.7B and 4B as base models
- **Options:** Qwen3 (text only) or Qwen3.5 (multimodal) small models; both Apache-2.0.
- **Choice:** Qwen3-1.7B for iteration and the browser demo, Qwen3-4B for the main result.
- **Why:** the task is text in, text out. Text-only weights are smaller to serve, load with the standard causal-LM
  classes in TRL, and need no vision stack in vLLM or llama.cpp.
- **Would change if:** the 4B model plateaus well below the hosted baseline and a Qwen3.5 model of the same size, tried
  on `dev`, does clearly better.

## Note: the base model's malformed JSON (2026-12-08)

Qwen3-4B with three examples often writes `"quote">...` where `"quote":"...` belongs. The scorer stays strict, as
fixed before training. Repairing that one slip would raise the base model's grounded F1 on `test-large` from 0.547
to 0.562, so it does not explain its distance from other systems.

## Note: stopping rules for local predictions (2026-12-08)

The first fine-tuned run (Qwen3-1.7B after SFT) took 130 seconds for every batch of eight answers, about the time it
takes to write the full 1,200-token limit, while the untrained 4B needed 15 to 70 seconds per batch. So in each batch
at least one answer kept going. The untrained 4B never wrote anything after a finished list, and its few
limit-length answers repeat one item over and over.

- **Decision:** each local answer now stops at the end of its JSON list, like a stop sequence, and an answer that
  writes the same item six times in a row is cut off and stays invalid, exactly as if it had reached the limit.
  Every prediction row records why it stopped: `done`, `loop` or `limit`.
- **Why:** the output contract is a JSON list and nothing else, so text after the list can never count; and greedy
  decoding does not leave a loop, so cutting one changes no score, only the hours it costs.
- **Open:** which of the two the fine-tuned model was doing. Its raw answers settle it, and if it never wrote the
  end-of-turn token, the training data needs a fix too.
