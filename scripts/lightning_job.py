"""Runs one of kaggle_job.py's jobs on a Lightning AI Studio instead of Kaggle: the same steps from the same commit,
with the inputs uploaded from this computer and the outputs downloaded back to it.

A free Studio stops after 4 hours and its GPU can be taken back, so one run lasts at most `--hours` (training pauses
10 minutes before, saving a checkpoint). The watcher then starts a fresh session and runs the job again: training
continues from the latest checkpoint, a finished training step is skipped, and predictions continue where they
stopped. It ends when the job is done or has failed, and stops the Studio either way.

    python scripts/lightning_job.py grpo  --model Qwen/Qwen3-1.7B --size 2b \\
        --input runs/casetune-data --input runs/sft-2b/adapter --fetch runs/grpo-2b
    python scripts/lightning_job.py serve --model Qwen/Qwen3-1.7B --size 2b \\
        --input runs/casetune-data --input runs/grpo-2b/adapter --fetch runs/serve-2b

An `--input` folder is uploaded under its own name, so pass an adapter as its `adapter` folder. Needs lightning-sdk
(not a project dependency) and LIGHTNING_USER_ID / LIGHTNING_API_KEY from Lightning's settings (Keys).
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

spec = importlib.util.spec_from_file_location("kaggle_job", Path(__file__).parent / "kaggle_job.py")
assert spec and spec.loader
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)

SESSION_HOURS = 4.0  # a free Studio stops after this long
POLL = 300


class Runner:
    def __init__(self, args: argparse.Namespace, name: str) -> None:
        from lightning_sdk import Machine, Studio

        self.args, self.name = args, name
        self.machine = getattr(Machine, args.machine)
        self.studio = Studio(name=args.studio, teamspace=args.teamspace, org=args.org, create_ok=True)
        self.base = ""

    def note(self, text: str) -> None:
        line = f"{datetime.now():%a %b %d %H:%M} {text}"
        print(line, flush=True)
        if self.args.log:
            with open(self.args.log, "a") as f:
                f.write(line + "\n")

    def sh(self, command: str) -> tuple[str, int]:
        out, code = self.studio.run_with_exit_code(command)
        return out.strip(), code

    def running(self) -> bool:
        return str(self.studio.status).lower().endswith("running")

    def fresh_session(self) -> None:
        """A new session, so the next run has all of the free Studio's hours."""
        if self.running():
            self.studio.stop()
        self.studio.start(self.machine, interruptible=self.args.interruptible)
        home, _ = self.sh("pwd")
        self.base = f"{home}/casetune/{self.name}"

    def upload(self, folder: Path) -> None:
        self.sh(f"mkdir -p {self.base}/input {self.base}/work")
        for i, path in enumerate(self.args.input):
            self.studio.upload_folder(str(path), f"{self.base}/input/{i}/{path.name}", progress_bar=False)
        self.studio.upload_file(str(folder / "job.py"), f"{self.base}/job.py", progress_bar=False)

    def launch(self, n: int) -> None:
        env = f"CASETUNE_INPUT={self.base}/input CASETUNE_WORK={self.base}/work"
        script = f"{env} python job.py > work/run-{n}.log 2>&1; echo $? > work/exit-code"
        self.sh(f"cd {self.base} && rm -f work/exit-code && nohup bash -c '{script}' > /dev/null 2>&1 &")

    def step(self) -> str:
        out, _ = self.sh(f"ls {self.base}/work/checkpoints 2>/dev/null | sort -t- -k2 -n | tail -1")
        return out.removeprefix("checkpoint-") or "0"

    def finished(self) -> bool:
        out, _ = self.sh(f"cat {self.base}/work/job-status.json 2>/dev/null")
        return '"finished": true' in out

    def exit_code(self) -> int | None:
        out, code = self.sh(f"cat {self.base}/work/exit-code 2>/dev/null")
        return int(out) if code == 0 and out.isdigit() else None

    def fetch(self) -> None:
        self.args.fetch.mkdir(parents=True, exist_ok=True)
        self.studio.download_folder(f"{self.base}/work", str(self.args.fetch))


def watch(runner: Runner, folder: Path) -> bool:
    name, args = runner.name, runner.args
    runner.fresh_session()
    runner.upload(folder)
    for n in range(1, args.runs + 1):
        runner.launch(n)
        runner.note(f"STARTED {name} on Lightning (run {n}, {args.machine}, {args.hours:.2f} h)")
        misses = 0
        while True:
            time.sleep(POLL)
            try:
                up = runner.running()
                code = runner.exit_code() if up else None
            except Exception as e:  # a network hiccup must not end a run that lasts days
                misses += 1
                print(f"check failed ({misses}): {type(e).__name__}: {str(e)[:200]}", flush=True)
                if misses == 6:
                    runner.note(f"ERROR {name} on Lightning: 30 minutes without an answer; still trying")
                continue
            misses = 0
            if not up:  # the session's hours ran out, or the GPU was taken back
                runner.note(f"PAUSED {name} on Lightning: the machine stopped; continuing from the last checkpoint")
                runner.fresh_session()
                break
            if code is None:
                continue
            if code != 0:
                runner.fetch()
                runner.note(f"FAILED {name} on Lightning (exit {code}): logs in {args.fetch}")
                return False
            if runner.finished():
                runner.fetch()
                runner.note(f"DONE {name} on Lightning: output in {args.fetch}")
                return True
            runner.note(f"PAUSED {name} on Lightning at step {runner.step()}; continuing in a fresh session")
            runner.fresh_session()
            break
    runner.fetch()
    runner.note(f"FAILED {name} on Lightning: not done after {args.runs} runs; output in {args.fetch}")
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["baseline", "sft", "grpo", "serve", "predict"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--size", required=True, help="short tag used in job names, e.g. 2b")
    ap.add_argument("--ablate", choices=["grounding"])
    ap.add_argument("--input", type=Path, action="append", required=True, help="a local folder the job reads")
    ap.add_argument("--fetch", type=Path, required=True, help="where the job's output folder is downloaded")
    ap.add_argument("--hours", type=float, default=3.5, help=f"one run's budget (a session lasts {SESSION_HOURS} h)")
    ap.add_argument("--runs", type=int, default=20, help="give up after this many runs")
    ap.add_argument("--machine", default="L4", help="a lightning_sdk Machine name, e.g. L4 or T4")
    ap.add_argument("--interruptible", action="store_true", help="cheaper, but the GPU can be taken back")
    ap.add_argument("--studio", default="casetune")
    ap.add_argument("--teamspace")
    ap.add_argument("--org")
    ap.add_argument("--log", help="append the job's events to this file too")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not 0.5 <= args.hours <= SESSION_HOURS - 0.25:
        ap.error(f"--hours must be between 0.5 and {SESSION_HOURS - 0.25}")
    for path in args.input:
        if not path.is_dir():
            ap.error(f"--input {path} is not a folder")

    commit = subprocess.run(["git", "rev-parse", "origin/main"], check=True, capture_output=True, text=True)
    name, _, steps = job.plan(args.job, args.model, args.size, args.ablate)
    folder = Path("runs/jobs") / f"{name}-lightning"
    job.write_job(folder, name, [], steps, commit.stdout.strip(), hours=args.hours)
    print(f"{name}: code at {commit.stdout.strip()[:7]}, inputs {[str(p) for p in args.input]}")
    if args.dry_run:
        return
    runner: Any = Runner(args, name)
    ok = False
    try:
        ok = watch(runner, folder)
    finally:
        if runner.running():
            runner.studio.stop()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
