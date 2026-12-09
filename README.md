# CaseTune

**A small open model, post-trained to pull facts out of personal-injury case files and quote the exact line each fact came from.**

An extension of [ClearCase](https://github.com/hrushh22/ClearCase), which turns a case file into a cited dashboard.
This repository adds the model behind it: data, post-training (SFT, then GRPO on a citation-grounding reward),
evaluation and serving.

**Status:** in progress. Baselines are measured; fine-tuned models are training. Their rows appear when a script has
written them to `results/`.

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

Hosted models run on free quotas, so they were scored on fewer cases. All rows below use the same 12 unseen cases (216 sources):

| System | Grounded F1 | Difference from the untrained 4B (95% CI) |
|---|---|---|
| ClearCase rules | 0.040 | -0.512 [-0.539, -0.485] |
| Keyword rules | 0.113 | -0.439 [-0.471, -0.400] |
| Qwen3-4B, 3 examples, untrained | 0.552 | — |
| Qwen3-1.7B + SFT | 0.850 | +0.298 [+0.274, +0.324] |
| Qwen3.8-27B (hosted), 3 examples | 0.950 | +0.398 [+0.375, +0.424] |
<!-- results:end -->

**What the baselines show**
- Hand-written rules look good on wordings they were built from and collapse on new ones.
- The untrained 4B model finds many facts but also returns many that were never asked for, and 30% of its
  answers on unseen case sources are not usable as the requested JSON.
- The large hosted model is the bar to approach.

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
[Train on Colab](https://colab.research.google.com/github/hrushh22/CaseTune/blob/main/colab/casetune_train.ipynb) · [Plan](PLAN.md) · [Data card](docs/data_card.md) · [Decisions](decisions.md) · [Licences and credits](THIRD_PARTY.md)

MIT licence.
