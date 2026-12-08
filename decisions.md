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
