# CaseTune

**A small open model, post-trained to pull facts out of personal-injury case files and quote the exact line each fact came from.**

Built on [ClearCase](https://github.com/hrushh22/ClearCase), a hackathon project that turns a case file into a cited
dashboard. This repository holds the work on top of it: data, post-training (SFT, then GRPO on a citation-grounding
reward), evaluation and serving.

**Status:** in progress. There are no results yet; numbers appear here only once a script has written them to
`results/`. All case data is synthetic.

## Why

A law firm's case files hold medical records. A model that runs on the firm's own hardware never sends them to an API.
The question this project answers: can a 2–4B model, trained with verifiable rewards, extract cited facts as well as a
large hosted model, at lower cost?

## Quickstart

```bash
make setup   # needs uv
make check   # lint, types, tests
```

## Documents

[Plan](PLAN.md) · [Decisions](decisions.md) · [Licences and credits](THIRD_PARTY.md)

MIT licence.
