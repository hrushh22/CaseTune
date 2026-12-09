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

## 8. Run on two free GPU services, and let training pause itself
- **Options:** paid GPUs; Colab; one long run on one service; Kaggle plus a Lightning AI Studio with runs that pause.
- **Choice:** Kaggle (T4, 30 GPU hours a week, 12 hours per run) and a Lightning free Studio (T4, 4-hour sessions).
  Training stops itself 10 minutes before its time budget, saves a checkpoint, exits with code 75, and the job continues
  from the latest checkpoint later. A chain runner starts the next job when quota allows. See
  [Training on free GPUs](docs/free-gpus.md).
- **Why:** the budget is $0, so paid GPUs are ruled out. Colab needs an open browser tab and cannot run in the
  background; its free allowance also ended during the 4B run. One long run does not fit: Kaggle stops a run at 12
  hours, a Studio at 4, and the weekly quota ran out in the middle of a run.
- **Cost:** a chain runner and a pause path to maintain (Lightning, in its recovery mode, needed a script that runs
  inside the Studio). A paused run waits for the next session, so wall-clock time is longer than GPU time.
- **Would change if:** a funded GPU became available; then runs would not need to pause.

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
- **Answered:** neither. All 1,896 raw answers are 1,200 exclamation marks: `!` is token 0, which is what argmax
  picks when every logit is NaN. See the next note.

## Note: the first 1.7B SFT run broke at step 1200 (2026-12-08)

Its log is healthy to step 1180 (loss 0.02 to 0.03, token accuracy 99.5%, gradient norm never above 0.84), then the
gradient norm is NaN at step 1200 and at every step after; the loss reads 0 and the accuracy 0 from then on. No
example is ever truncated (sources that do not fit are skipped), so no batch had an empty target. The model runs in
float16 on a T4 (no bfloat16), and training ran with `fp16=False`: no mixed precision, so no loss scaler, the part
that checks every gradient for overflow and skips that step. One batch overflowed, AdamW applied the NaN, and every
LoRA weight became NaN. Only the last checkpoint was kept, so nothing usable survived.

- **Decision:** SFT and GRPO now train with `fp16=True` on a GPU (mixed precision with a loss scaler: an overflowing
  step is skipped, not applied), with the LoRA weights in float32 (TRL turns a 4-bit model's LoRA weights into
  bfloat16, which a T4 lacks and the loss scaler refuses); a guard stops training the moment a trainable weight is NaN, before anything is
  saved; two checkpoints are kept; and loading an adapter with NaN weights fails at once instead of producing
  hours of `!!!!`.
- **Why:** this is the standard QLoRA setup on a T4, and the guard turns a silent 12-hour loss into a stop at the
  first bad step with the last good checkpoint still on disk.
- **Cost:** 12 Kaggle GPU hours (3.5 h of training, 8.5 h predicting `!`). The 1.7B SFT runs again.

## Note: the fine-tuned 1.7B misses half the money amounts on unseen templates (2026-12-08)

On test-large the 1.7B after SFT finds 82% of the gold fields but only 52% of the money amounts, fewer than the
untrained 4B (63%). By kind of field (recall, SFT 1.7B vs untrained 4B): codes 0.95 vs 0.82, names 0.91 vs 0.53,
text 0.87 vs 0.65, dates 0.84 vs 0.70, money 0.52 vs 0.63. Money is the only kind where fine-tuning lost ground.
Of the 186 missed amounts, 64 were found but filed under the wrong money field, mostly the three a negotiation
letter can hold: a demand read as an offer (21), an offer as a lien (13), a lien as a demand (13). The other 122 were
not extracted at all. The unseen templates word these roles in ways the training templates do not ("Opening figure put
to the carrier: $243,500" is the demand, "The most we can extend at this time is $208,000" the offer, "We seek
reimbursement of $9,550.89 from any recovery" the lien), and the model also takes decoy amounts such as a body-shop
quote or a copying charge. The likely cause is that SFT tied each money field to the wording it saw rather than to who
is asking whom for the money. (Contracts and receipts have no money fields, so their 0.0 means n/a.)

- **Decision:** no change to the SFT data before the GRPO runs. GRPO rewards every grounded field it finds, so its
  money recall on test-large is the test of whether reinforcement learning fixes what SFT memorised. If it does not,
  the next step is more money wordings in the training templates, scored on test-large as before.
- **Why:** test-large stays unseen only if its wordings are not copied into training; GRPO is already planned and
  answers the question for free.
