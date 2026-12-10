# CaseTune

**A small open model, post-trained to pull facts out of personal-injury case files and quote the exact line each fact came from.**

An extension of [ClearCase](https://github.com/hrushh22/ClearCase), which turns a case file into a cited dashboard.
This repository adds the model behind it: data, post-training (SFT, then GRPO on a citation-grounding reward),
evaluation and serving.

**Status:** in progress. The 1.7B model is done (SFT, then GRPO) and so are the scorer check, serving and a first run
inside ClearCase. Still to come: the 4B model, the run without the grounding reward, and ClearCase again with its
fixes. Rows appear when a script has written them to `results/`.

**[Try the results explorer →](https://hrushh22.github.io/CaseTune/)** See what each system returned on the same sources, with every quote highlighted.

## Why
A law firm's case files hold medical records. A model that runs on the firm's own hardware never sends them to an API.
The question: how close can a 2–4B model, trained with verifiable rewards, get to a large hosted model at citing facts?

## Results so far
<!-- results:start -->
**Grounded field F1** (higher is better): a fact counts only if its value is right *and* its quote, found on the cited source, states it.

| System | Case sources, seen templates | Case sources, unseen templates | Real contracts | Real receipts |
|---|---|---|---|---|
| ClearCase rules | 0.253 | 0.033 | — | — |
| Keyword rules | 0.878 | 0.107 | — | — |
| Qwen3-4B, 3 examples, untrained | 0.587 | 0.547 | 0.143 | 0.768 |
| Qwen3-1.7B + SFT | 0.990 | 0.837 | 0.629 | 0.916 |
| Qwen3-1.7B + SFT + GRPO | 0.988 | 0.847 | 0.756 | 0.914 |

Hosted models run on free quotas, so they were scored on fewer cases. All rows below use the same 12 unseen cases (216 sources):

| System | Grounded F1 | Difference from the untrained 4B (95% CI) |
|---|---|---|
| ClearCase rules | 0.040 | -0.512 [-0.539, -0.485] |
| Keyword rules | 0.113 | -0.439 [-0.471, -0.400] |
| Qwen3-4B, 3 examples, untrained | 0.552 | — |
| Qwen3-1.7B + SFT | 0.850 | +0.298 [+0.274, +0.324] |
| Qwen3-1.7B + SFT + GRPO | 0.860 | +0.308 [+0.284, +0.331] |
| Qwen3.8-27B (hosted), 3 examples | 0.950 | +0.398 [+0.375, +0.424] |
<!-- results:end -->

**What the baselines show**
- Hand-written rules look good on wordings they were built from and collapse on new ones.
- The untrained 4B model finds many facts but also returns many that were never asked for, and 30% of its
  answers on unseen case sources are not usable as the requested JSON.
- The large hosted model is the bar to approach.

**What fine-tuning shows so far**
- SFT takes Qwen3-1.7B from below the untrained 4B to 0.837 on unseen templates: +0.298 over the 4B on the same 12
  cases, with a confidence interval far from zero. On case sources every quote it gives is on the source it cites,
  and 99.7% of its answers are valid JSON.
- It is still 0.10 short of the hosted 27B model.
- Its weak spot is money: it finds 52% of the amounts on unseen templates, fewer than the untrained 4B (63%), the only
  kind of field where fine-tuning lost ground. A third of the misses are the right amount under the wrong field: a
  demand read as an offer, an offer as a lien. GRPO is the next test of this ([details](decisions.md)).

**Can the scorer be trusted?** Free-text values, such as a diagnosis, can be worded differently and still mean the
same thing; the scorer decides that with a fuzzy-match rule. A person labeled 65 such value pairs, sampled across
similarity levels, without seeing either automatic verdict. The scorer agreed with the person on 84.6% of them (Cohen's
κ 0.69), an LLM judge (Qwen3.8-27B) on 83.1% (κ 0.66). The cheap rule is as reliable as the LLM judge, so the scores
above need no LLM.

## Serving
The merged GRPO model served with vLLM 0.35.0 on one Tesla T4, 144 requests per level, one request per source, scored on the same 720 test-large sources. The price is an assumed $0.35 per GPU hour. A case is 18 sources, so the cost per case uses the requests per second at 16 concurrent requests.

| | fp16 | 4-bit (bitsandbytes) |
|---|---|---|
| Grounded F1, test-large | 0.841 | 0.843 |
| Citation precision | 1.000 | 1.000 |
| Weights in GPU memory | 3.22 GiB | 1.33 GiB |
| Requests per second, 1 concurrent | 0.42 | 0.35 |
| Latency p50 / p95 (s), 1 concurrent | 2.4 / 4.7 | 2.7 / 5.8 |
| Requests per second, 4 concurrent | 1.22 | 0.65 |
| Latency p50 / p95 (s), 4 concurrent | 3.3 / 6.3 | 6.1 / 12.9 |
| Requests per second, 16 concurrent | 2.56 | 0.97 |
| Latency p50 / p95 (s), 16 concurrent | 6.1 / 11.6 | 16.0 / 32.1 |
| Dollars per case at $0.35/h | $0.0007 | $0.0018 |

4-bit kept accuracy but was 2.6x slower than fp16 at 16 concurrent requests (0.97 against 2.56 requests per second) and 1.2x slower at one: bitsandbytes stores the weights in 4 bits but turns them back into fp16 for every matrix multiply, so the smaller weights bought memory, not speed.

A llama.cpp build of the same model is `casetune-q4_k_m.gguf`: Q4_K_M of the GRPO 1.7B model, 1.1 GB (1,107,408,736 bytes). It is not stored in this repository. The predictions of both served variants are in `results/serving/` (gzipped); they are not published as separate systems, so the tables above are unchanged.

## Inside ClearCase
The first end-to-end run: ClearCase's own pipeline and scorer on its 6 test cases with real OCR, once with its built-in
rules and once reading documents through the 1.7B GRPO model behind vLLM (fp16). Files: `results/clearcase/`.

| | ClearCase rules | CaseTune, first run |
|---|---|---|
| Issue recall | 1.000 | 0.767 |
| Issue precision | 1.000 | 0.590 |
| Unplanned findings | 0 | 16 |
| Lien accuracy | 1.000 | 0.000 |
| Stage accuracy | 1.000 | 0.500 |
| Key fact recall | 0.931 | 0.985 |
| Seconds per case | 9.3 | 112.1 |

The model found more of the key facts, yet ClearCase did worse with them. Much of that was how ClearCase turned the
model's fields into its own facts (see "What failed"). The fix is on ClearCase's
[`upgrade/casetune`](https://github.com/hrushh22/ClearCase/tree/upgrade/casetune) branch. Fed correct answers in
CaseTune's format, it scores lien and stage accuracy 1.0, issue precision 1.0 and recall 0.80. That checks the mapping,
not the model: the model has not been rerun through the fixed code yet. The 6 issues still missed (a missing document, a
flagged account, a prior injury) have no field in CaseTune's schema. The rules' perfect score is on test cases they were
tuned against, so it is not a fair ceiling.

## What failed
- **12 GPU hours lost to NaN.** The first 1.7B SFT run trained in float16 without a loss scaler. One overflowing step at
  step 1,200 turned every LoRA weight into NaN, and all 1,896 answers came out as `!!!!`: `!` is token 0, which argmax
  picks when every logit is NaN. Training now uses mixed precision, whose loss scaler skips such a step, and a guard
  stops a run at the first NaN weight, before it overwrites a good checkpoint.
- **The fix failed at step 1.** TRL stores a 4-bit model's LoRA weights in bfloat16, which a T4 GPU lacks and the
  float16 loss scaler refuses. The weights are cast back to float32 after the trainer is built.
- **Free GPU time runs out mid-run.** Colab's free GPU allowance ended during the 4B run, and Kaggle gives 30 GPU hours a
  week. Runs now pause at a set time with a checkpoint of their last step and continue in the next session.
- **4-bit serving did not start.** The newest vLLM had moved bitsandbytes into a separate plugin. The job now pins the
  vLLM version and installs the plugin, and a rerun redoes only the part that failed.
- **A zero that was not the model.** Lien accuracy inside ClearCase was 0.0 on all 6 cases. CaseTune returns a lien
  amount and its lienholder as two fields, and ClearCase kept them as two facts while its checks need one. Its facts
  also had no source date, so offers and demands were ignored when working out a case's stage.

Each of these is written up with its evidence in [decisions](decisions.md).

## Training on free GPUs
Everything ran on free GPUs, $0: Kaggle (T4, 30 GPU hours a week, 12 hours per run) and a Lightning AI free Studio
(T4, 4-hour sessions). A run pauses itself 10 minutes before its time budget, saves a checkpoint, exits with code 75
and continues from it in the next session. A chain runner pushes the next job when quota allows. The 4B SFT run, for
example, paused at step 1,097 of 1,980 and continues when Kaggle's quota resets. Design and commands:
[Training on free GPUs](docs/free-gpus.md).

## How it works
```mermaid
flowchart LR
  A[Page, note, email or field] --> B[Model]
  B --> C["JSON: field, value, quote, source, page"]
  C --> D{Quote on the source<br>and states the value?}
  D -- yes --> E[Counted and shown with its source]
  D -- no --> F[Not counted]
```
The same check that scores the model is the GRPO reward, so training pushes toward answers a person can verify.

## Data
| Task | What | Real? |
|---|---|---|
| Case sources | notes, emails, fields and scanned pages of personal-injury files | synthetic (real ones are private) |
| Contracts | CUAD, lawyer-labeled | real |
| Receipts | CORD | real |

Training and test case sources use different wordings, layouts and names. See the [data card](docs/data_card.md) for
splits, leakage checks and known limits.

## Quickstart
```bash
make setup   # needs uv
make check   # lint, types, tests, and the eval gate that re-scores saved predictions
make data    # download the real datasets and build every split (no account needed)
```

## Documents
[Train on Colab](https://colab.research.google.com/github/hrushh22/CaseTune/blob/main/colab/casetune_train.ipynb) · [Plan](PLAN.md) · [Data card](docs/data_card.md) · [Decisions](decisions.md) · [Model card](docs/model_card.md) · [Licences and credits](THIRD_PARTY.md)

MIT licence.
