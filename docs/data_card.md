# Data card

Rebuild everything with `dvc repro` (or `python scripts/fetch_data.py && python -m casetune.gen.build`).
Counts and leakage results are written by `scripts/check_data.py` to [`results/data_checks.json`](../results/data_checks.json).

## Why some data is synthetic
Real personal-injury case files are private medical records, and we found no public dataset of them with labeled,
quotable facts. The product task is therefore generated; two real, expert-labeled datasets test whether the method
holds on documents nobody here wrote.

| Task | Source | Real? | Licence |
|---|---|---|---|
| Case sources (`pi`) | generator in `src/casetune/gen` | synthetic text; scans are real OCR of rendered, degraded pages | MIT (this repo) |
| Contracts | [CUAD v1](https://www.atticusprojectai.org/cuad), The Atticus Project | real contracts, lawyer-labeled spans | CC BY 4.0 |
| Receipts | [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), NAVER CLOVA | real receipts, labeled words | CC BY 4.0 |
| Exam findings inside clinical pages | [MTSamples](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) | real transcription samples | CC0, as published on Kaggle |

## Format
One *source* (document page, note, email or field) with every extractable item: `{field, value, quote, source_id, page}`.
Each distinct value appears once per source; the quote is a line that states it.

## Case sources
- Every value the generator writes into a source becomes a gold item, so labels are complete by construction.
- Look-alikes that must not be extracted: birth and letter dates, future appointments, fees, case-value estimates,
  reserves, the client's own no-fault limit, unrelated claim numbers.
- **Two pools.** Training uses one set of wordings, layouts, surnames, providers and payers. `dev`, `test-large` and
  `holdout-large` use only the other. `test-seen` uses the training wordings with new cases, to measure the gap.
- 30–35% of document pages are rendered, degraded like an office scan or fax, and read with RapidOCR (the same
  settings ClearCase uses). Items whose value OCR destroyed are neither rewarded nor penalized.

## Contracts
Contracts are cut into pages of at most 1,800 characters. Twelve CUAD categories are used; clause spans are
truncated to 40 words. Only 15% of pages with nothing to extract are kept. Splits are by contract.

## Receipts
Rows are rebuilt from CORD's word boxes (annotators' transcriptions, not our OCR). Official splits are kept.

## Leakage checks
- Word 5-gram Jaccard ≥ 0.6 between training and held-out sources. Case sources: none. Real data repeats (the same
  order, the same boilerplate), so matching sources are removed from **training**.
- No person, provider or payer name of the case splits occurs in training.
- No page of ClearCase's own cases occurs in training.

## Known limits
- Case sources are simpler than real files: one fact per sentence, a limited vocabulary of injuries and wordings.
  Results on them say how a model handles unseen phrasing, not how it would do on a law firm's files.
- English only; US formats for case sources; Indonesian receipts.
- CUAD labels some, not all, mentions of a party, so contract precision is a lower bound.
