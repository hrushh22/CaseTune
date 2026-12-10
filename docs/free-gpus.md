# Training on free GPUs

Everything in this project, training included, ran on free GPUs. Budget: $0.

## The constraint
| Service | GPU | Limits |
|---|---|---|
| Kaggle | T4 | 30 GPU hours a week; 12 hours per run (the run is killed, and its output may be lost); 2 sessions at once |
| Lightning AI free Studio | T4 | a session stops after 4 hours |

A 4B SFT run (1,980 steps) plus the predictions that score it do not fit in one session, and the weekly quota can run out in the middle of a run. So a job has to stop cleanly and carry on later.

## The design
```mermaid
flowchart LR
  R[Chain runner<br>on the author's computer] -->|pushes next job when quota allows,<br>hours sized from quota left| K[Kaggle job<br>T4, 12 h cap]
  R -->|restarts the Studio after each session| L[Lightning Studio<br>T4, 4 h sessions]
  K --> T[Train until 10 min<br>before the budget ends]
  L --> T
  T --> C[Checkpoint saved,<br>exit code 75]
  C -->|Kaggle: private dataset<br>Lightning: Studio disk| U[Next session resumes<br>from latest checkpoint]
  U --> T
  T -->|training finished| P[Predictions<br>resume where they stopped]
  P --> O[Outputs: adapter,<br>predictions, job-status.json]
  O --> S[Scored into results/]
```

- **Kaggle jobs** are rendered by `scripts/kaggle_job.py`. Code comes from the public repository at a pinned commit;
  data and adapters come from earlier jobs' outputs. No secrets go to Kaggle.
- **The chain runner** (a small script on the author's computer, not in this repository) submits the next job when GPU quota allows. It sizes each run's hours
  from the quota left. Kaggle's quota figure leaves out runs still going, so the runner subtracts those itself.
- **Lightning.** The platform was in a recovery mode after a security incident (Nov 2026): remote commands into
  Studios and uploads into Studios were refused. So `scripts/lightning_chain.sh` runs inside the Studio, started by its
  `on_start` hook, and reads its inputs from the teamspace Drive. A keeper on the author's computer restarts the Studio
  after each 4-hour session and downloads the results. `scripts/lightning_job.py` is the remote-command version, for
  when Lightning allows it.

## Pause and resume
- `CASETUNE_HOURS` sets the time budget of a run (default 11.5 h on Kaggle; the chain script passes what is left of
  the 4-hour session less 15 minutes). The job turns it into `CASETUNE_STOP_AT`, a Unix time.
- A `TrainerCallback` (`time_limit` in `src/casetune/train/guard.py`) checks the clock after every step. At
  `CASETUNE_STOP_AT`, 10 minutes before the budget ends, it saves a checkpoint of that exact step and stops training.
- The process exits with code **75** (`PAUSED`). Any other non-zero code is a failure. 0 with no `finished` flag in
  `job-status.json` is also a pause, so the chain tells the cases apart.
- The next run continues from the latest checkpoint. On Kaggle the checkpoint folder is uploaded as a private Kaggle
  dataset and passed with `--resume`. On Lightning it stays on the Studio's disk.
- A finished training step is skipped on restart. Predictions resume where they stopped.
- A NaN guard (same file) stops a run before it can overwrite a good checkpoint; two checkpoints are kept.

Example: 4B SFT run 1 paused at step 1,097 of 1,980 after 3.75 h (loss 0.21 to 0.008, no NaN). It continues when
Kaggle's quota resets. Why the pause design exists: see "What failed" in the [README](../README.md) and the
[decisions](../decisions.md).

## GPU time used so far
Wall-clock time of each run, including start-up and package installs, from the runners' logs.

| Run | Where | Hours |
|---|---|---|
| 4B SFT, to step 1,097 of 1,980 | Kaggle T4 | 3.75 |
| 1.7B GRPO | Lightning T4 | 6.9 |
| Serving (two runs: the 4-bit part was redone) | Lightning T4 | 1.0 |
| 1.7B GRPO without the grounding reward (predictions unfinished) | Lightning T4 | 5.6 |

The 1.7B SFT runs also ran on Kaggle, including about 12 hours lost to the NaN run described in the README.

## How to run each piece
Kaggle (needs the Kaggle CLI and `KAGGLE_API_TOKEN`; `--dry-run` writes the job folder without submitting):
```bash
python scripts/kaggle_job.py sft  --model Qwen/Qwen3-4B --size 4b
python scripts/kaggle_job.py sft  --model Qwen/Qwen3-4B --size 4b --resume hmehta1199/casetune-sft-4b-checkpoint
python scripts/kaggle_job.py grpo --model Qwen/Qwen3-4B --size 4b
python scripts/kaggle_job.py sft  --model Qwen/Qwen3-4B --size 4b --hours 6   # less than the 11.5 h default
```
Lightning, from the computer (when remote commands are allowed; needs `lightning-sdk` and a `lightning login`):
```bash
python scripts/lightning_job.py grpo --model Qwen/Qwen3-1.7B --size 2b \
    --input runs/casetune-data --input runs/sft-2b/adapter --fetch runs/grpo-2b
```
Lightning, inside the Studio (once, from the Studio's terminal; it then runs at every Studio start):
```bash
bash /teamspace/uploads/casetune/lightning_chain.sh install
```
Progress is in `casetune/chain.log` and `casetune/status` in the Studio.
