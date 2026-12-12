"""Writes and submits one Kaggle job (on a GPU, except the serving rehearsal). No secrets go to Kaggle: code comes
from the public repository, data and adapters come from earlier jobs' outputs.

    python scripts/kaggle_job.py baseline --model Qwen/Qwen3-4B --size 4b
    python scripts/kaggle_job.py sft      --model Qwen/Qwen3-4B --size 4b
    python scripts/kaggle_job.py sft      --model Qwen/Qwen3-4B --size 4b --resume hmehta1199/casetune-sft-4b-checkpoint
    python scripts/kaggle_job.py grpo     --model Qwen/Qwen3-4B --size 4b
    python scripts/kaggle_job.py grpo     --model Qwen/Qwen3-1.7B --size 2b --ablate grounding
    python scripts/kaggle_job.py serve    --model Qwen/Qwen3-4B --size 4b
    python scripts/kaggle_job.py servecheck --model Qwen/Qwen3-1.7B --size 2b   # its CPU steps, on a CPU, beforehand
    python scripts/kaggle_job.py predict  --model Qwen/Qwen3-1.7B --size 2b   # again from a finished SFT adapter
    python scripts/kaggle_job.py probe    --model Qwen/Qwen3-1.7B --size 2b   # 150 steps, then 32 answers, raw

Kaggle stops a run at 12 hours and may then keep none of its output, so the steps share an 11.5-hour budget, or less
with `--hours` (the GPU quota left this week, say). SFT and GRPO pause 10 minutes before it runs out and save a
checkpoint of their last step; a step that still runs out is stopped. Either way what was written is kept.

`--resume` (sft, grpo) names a private Kaggle dataset holding Trainer checkpoint folders (trainer_state.json and the
rest), such as a paused job's checkpoints: training continues from the latest one.

`--sft-dataset` (predict, grpo, servecheck) takes the adapter from a private Kaggle dataset instead of the sft
kernel's output, e.g. a Lightning-trained adapter uploaded via `kaggle datasets create`:
    python scripts/kaggle_job.py predict --model Qwen/Qwen3-1.7B --size 2b --sft-dataset hmehta1199/my-adapter

Needs the Kaggle CLI and KAGGLE_API_TOKEN. `--dry-run` writes the job folder without submitting it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

USER = "hmehta1199"
REPO = "https://github.com/hrushh22/CaseTune.git"
PACKAGES = [
    "trl==1.19.0",
    "transformers==5.27.0",
    "peft==0.22.0",
    "bitsandbytes==0.50.2",
    "accelerate",
    "rapidfuzz==3.*",
]
SPLITS = ["dev", "test-seen", "test-large", "contracts-test", "receipts-test"]
DATA_JOB = f"{USER}/casetune-data"

BUDGET_HOURS = 11.5  # Kaggle stops a run at 12 hours

TEMPLATE = """import json, os, shutil, subprocess, sys, time
from pathlib import Path

REPO, COMMIT, PACKAGES, STEPS, RESUME, BUDGET = json.loads({payload!r})
CLEARCASE = "https://github.com/hrushh22/ClearCase.git"
DEADLINE = time.time() + float(os.environ.get("CASETUNE_HOURS", BUDGET / 3600)) * 3600  # a machine may say less
PAUSED = 75  # a step that hit its time limit and saved a checkpoint to continue from
inputs = Path(os.environ.get("CASETUNE_INPUT", "/kaggle/input"))  # Kaggle's folders, unless another machine says
WORK = os.environ.get("CASETUNE_WORK", "/kaggle/working")


def sh(*cmd, cwd=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


for old in ("/tmp/casetune", "/tmp/clearcase", "/tmp/vllm", "/tmp/cc"):  # left by an earlier run on this machine
    shutil.rmtree(old, ignore_errors=True)
sh("git", "clone", "-q", REPO, "/tmp/casetune")
sh("git", "checkout", "-q", COMMIT, cwd="/tmp/casetune")
sh(sys.executable, "-m", "pip", "install", "-q", *PACKAGES)
os.environ["PYTHONPATH"] = "/tmp/casetune/src"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CASETUNE_STOP_AT"] = str(DEADLINE - 600)  # training pauses 10 minutes early, saving its last step

paths = {{"units": str(next(inputs.rglob("train.jsonl")).parent), "out": WORK}}
adapters = [p.parent for p in inputs.rglob("adapter_config.json")]  # flat datasets (uploaded directly) also match
if adapters:
    paths["adapter"] = str(adapters[0])
shutil.copy(next(inputs.rglob("data_checks_ocr.json")), f"{{WORK}}/data_checks_ocr.json")
if RESUME:  # a checkpoint saved elsewhere: the Trainer continues from the latest one
    step, state = max((json.loads(p.read_text())["global_step"], p) for p in inputs.rglob("trainer_state.json"))
    shutil.copytree(state.parent, f"{{WORK}}/checkpoints/checkpoint-{{step}}")
    print("resuming from step", step, flush=True)
serving = [args for module, args in STEPS if module == "casetune.serve.run"]
if serving:
    sh(sys.executable, "-m", "pip", "install", "-q", "uv")
if any("--no-vllm" not in args for args in serving):  # vLLM pins its own torch
    # since vLLM 0.35, bitsandbytes (the 4-bit variant) is the separate vllm-bnb-plugin
    sh(sys.executable, "-m", "uv", "venv", "-q", "/tmp/vllm", "--python", sys.executable)
    vllm = ["vllm==0.35.0", "vllm-bnb-plugin", "bitsandbytes"]
    sh(sys.executable, "-m", "uv", "pip", "install", "-q", "--python", "/tmp/vllm/bin/python", *vllm)
if serving:
    sh("git", "clone", "-q", "--depth", "1", "-b", "upgrade/casetune", CLEARCASE, "/tmp/clearcase")
    sh(sys.executable, "-m", "uv", "venv", "-q", "/tmp/cc", "--python", "3.12")  # its OCR needs Python < 3.13
    requirements = "/tmp/clearcase/backend/requirements.txt"
    sh(sys.executable, "-m", "uv", "pip", "install", "-q", "--python", "/tmp/cc/bin/python", "-r", requirements)
finished = True
for module, args in STEPS:
    trains = module.startswith("casetune.train.") and module != "casetune.train.predict"
    if trains and Path(WORK, "adapter", "adapter_config.json").exists():  # saved only once training has finished
        print("skipping", module, "(its adapter is already saved): this machine kept the folder", flush=True)
        continue
    cmd = [sys.executable, "-m", module, *(a.format(**paths) for a in args)]
    print("+", " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, check=True, timeout=max(60, DEADLINE - time.time()))
    except subprocess.TimeoutExpired:
        print("STOPPED: out of time; keeping what was written so far", flush=True)
        finished = False
        break
    except subprocess.CalledProcessError as e:
        if e.returncode != PAUSED:
            raise
        print("PAUSED: time limit reached; the checkpoint to continue from is in checkpoints/", flush=True)
        finished = False
        break
if finished:
    shutil.rmtree(f"{{WORK}}/checkpoints", ignore_errors=True)
Path(WORK, "job-status.json").write_text(json.dumps({{"finished": finished}}))
"""


def predict_step(model: str, adapter: str | None, folder: str, shots: bool = False) -> list[object]:
    args = ["--units", "{units}", "--model", model, "--out", "{out}/" + folder]
    for split in SPLITS:
        args += ["--split", split]
    if adapter:
        args += ["--adapter", adapter]
    if shots:
        args.append("--shots")
    return ["casetune.train.predict", args]


def plan(job: str, model: str, size: str, ablate: str | None) -> tuple[str, list[str], list[list[object]]]:
    """(kernel name, jobs whose outputs it reads, steps to run)."""
    if job == "baseline":
        return f"casetune-base-{size}", [DATA_JOB], [predict_step(model, None, "predictions", shots=True)]
    if job == "sft":
        train = ["casetune.train.sft", ["--units", "{units}", "--model", model, "--out", "{out}"]]
        return f"casetune-sft-{size}", [DATA_JOB], [train, predict_step(model, "{out}/adapter", "predictions")]
    if job == "serve":  # measures the final model: GRPO's adapter
        args = ["--model", model, "--adapter", "{adapter}", "--units", "{units}", "--out", "{out}"]
        args += ["--vllm-python", "/tmp/vllm/bin/python", "--gguf"]
        args += ["--clearcase", "/tmp/clearcase", "--clearcase-python", "/tmp/cc/bin/python"]
        return f"casetune-serve-{size}", [DATA_JOB, f"{USER}/casetune-grpo-{size}"], [["casetune.serve.run", args]]
    if job == "clearcase":  # ClearCase with the GRPO model again, e.g. after a fix on its upgrade/casetune branch
        args = ["--model", model, "--adapter", "{adapter}", "--units", "{units}", "--out", "{out}"]
        args += ["--vllm-python", "/tmp/vllm/bin/python", "--only-clearcase"]
        args += ["--clearcase", "/tmp/clearcase", "--clearcase-python", "/tmp/cc/bin/python"]
        return f"casetune-clearcase-{size}", [DATA_JOB, f"{USER}/casetune-grpo-{size}"], [["casetune.serve.run", args]]
    if job == "servecheck":  # the serving job's merge, GGUF and ClearCase steps on a CPU, with the SFT adapter
        args = ["--model", model, "--adapter", "{adapter}", "--units", "{units}", "--out", "{out}"]
        args += ["--gguf", "--no-vllm", "--clearcase", "/tmp/clearcase", "--clearcase-python", "/tmp/cc/bin/python"]
        return f"casetune-servecheck-{size}", [DATA_JOB, f"{USER}/casetune-sft-{size}"], [["casetune.serve.run", args]]
    if job == "predict":  # predictions again from a finished SFT run's adapter
        steps = [predict_step(model, "{adapter}", "predictions")]
        return f"casetune-sft-{size}-predict", [DATA_JOB, f"{USER}/casetune-sft-{size}"], steps
    if job == "probe":  # a few minutes of training, then a few answers: do they stop, and how long are they?
        train = ["casetune.train.sft", ["--units", "{units}", "--model", model, "--out", "{out}", "--max-steps", "150"]]
        args = ["--units", "{units}", "--model", model, "--adapter", "{out}/adapter", "--out", "{out}/predictions"]
        args += ["--split", "dev", "--split", "contracts-test", "--limit", "16"]
        return f"casetune-probe-{size}", [DATA_JOB], [train, ["casetune.train.predict", args]]
    name = f"casetune-grpo-{size}" + ("-noground" if ablate else "")
    args = ["--units", "{units}", "--model", model, "--adapter", "{adapter}", "--out", "{out}"]
    if ablate:
        args += ["--ablate", ablate]
    steps = [["casetune.train.grpo", args], predict_step(model, "{out}/adapter", "predictions")]
    return name, [DATA_JOB, f"{USER}/casetune-sft-{size}"], steps


def from_dataset(sources: list[str], sft_dataset: str | None, size: str) -> tuple[list[str], list[str]]:
    """Remove the SFT kernel source and return a dataset source list instead."""
    if not sft_dataset:
        return sources, []
    return [s for s in sources if s == DATA_JOB], [sft_dataset]


def write_job(
    folder: Path,
    name: str,
    sources: list[str],
    steps: list[list[object]],
    commit: str,
    resume: str | None = None,
    hours: float = BUDGET_HOURS,
    gpu: bool = True,
    datasets: list[str] | None = None,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    payload = json.dumps([REPO, commit, PACKAGES, steps, bool(resume), hours * 3600])
    (folder / "job.py").write_text(TEMPLATE.format(payload=payload), encoding="utf-8")
    metadata = {
        "id": f"{USER}/{name}",
        "title": name,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": True,
        "dataset_sources": ([resume] if resume else []) + (datasets or []),
        "competition_sources": [],
        "kernel_sources": sources,
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["baseline", "sft", "grpo", "serve", "clearcase", "servecheck", "probe", "predict"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--size", required=True, help="short tag used in job names, e.g. 4b")
    ap.add_argument("--ablate", choices=["grounding"])
    ap.add_argument("--resume", help="sft or grpo: Kaggle dataset with a Trainer checkpoint to continue from")
    ap.add_argument("--sft-dataset", help="predict, grpo, servecheck: Kaggle dataset holding an adapter/ folder")
    ap.add_argument("--hours", type=float, default=BUDGET_HOURS, help="end the run by then, e.g. the GPU quota left")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.resume and args.job not in ("sft", "grpo"):
        ap.error("--resume is for the sft and grpo jobs")
    if args.sft_dataset and args.job not in ("grpo", "predict", "servecheck", "clearcase"):
        ap.error("--sft-dataset is for the grpo, predict and servecheck jobs")
    if not 0.5 <= args.hours <= BUDGET_HOURS:
        ap.error(f"--hours must be between 0.5 and {BUDGET_HOURS}")

    commit = subprocess.run(["git", "rev-parse", "origin/main"], check=True, capture_output=True, text=True)
    name, sources, steps = plan(args.job, args.model, args.size, args.ablate)
    sources, datasets = from_dataset(sources, args.sft_dataset, args.size)
    folder = Path("runs/jobs") / name
    write_job(folder, name, sources, steps, commit.stdout.strip(), args.resume, args.hours, args.job != "servecheck", datasets)
    print(f"{name}: code at {commit.stdout.strip()[:7]}, inputs {sources + datasets}")
    if not args.dry_run:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(folder)], check=True)


if __name__ == "__main__":
    main()
