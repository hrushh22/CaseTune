# CaseTune

**A small open model, post-trained to pull facts out of personal-injury case files and quote the exact line each fact came from.**

An extension of [ClearCase](https://github.com/hrushh22/ClearCase), which turns a case file into a cited dashboard.
This repository adds the model behind it: data, post-training (SFT, then GRPO on a citation-grounding reward),
evaluation and serving.

**Status:** in progress. The data pipeline and scoring are built; no model results yet. Numbers appear here only once
a script has written them to `results/`.

## Data
| Task | What | Real? |
|---|---|---|
| Case sources | notes, emails, fields and scanned pages of personal-injury files | synthetic (real ones are private) |
| Contracts | CUAD, lawyer-labeled | real |
| Receipts | CORD | real |

See the [data card](docs/data_card.md) for splits and leakage checks.

## Why

A law firm's case files hold medical records. A model that runs on the firm's own hardware never sends them to an API.
The question this project answers: can a 2–4B model, trained with verifiable rewards, extract cited facts as well as a
large hosted model, at lower cost?

## Quickstart

```bash
make setup   # needs uv
make check   # lint, types, tests
make data    # download the real datasets and build every split (no account needed)
```

## Documents

[Train on Colab](https://colab.research.google.com/github/hrushh22/CaseTune/blob/main/colab/casetune_train.ipynb) · [Plan](PLAN.md) · [Data card](docs/data_card.md) · [Decisions](decisions.md) · [Licences and credits](THIRD_PARTY.md)

MIT licence.
