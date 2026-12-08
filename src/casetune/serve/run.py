"""The whole serving measurement on one GPU machine:

    python -m casetune.serve.run --model ID --adapter DIR --units DIR --out DIR --vllm-python /path/to/python

Merges the adapter, serves it with vLLM at 16-bit and then 4-bit, scores the served answers on test-large and
load-tests each, and optionally exports a 4-bit GGUF for llama.cpp. vLLM runs from its own environment.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..api import Client
from ..gen.build import read
from ..report import score
from ..schema import Unit
from .benchmark import NO_THINKING, benchmark

PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}/v1"
VARIANTS = {"fp16": [], "4bit": ["--quantization", "bitsandbytes"]}
LLAMA_CPP = "https://github.com/ggml-org/llama.cpp.git"


def server_command(python: str, merged: Path, variant: str) -> list[str]:
    return [
        python,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(merged),
        "--served-model-name",
        "casetune",
        "--port",
        str(PORT),
        "--dtype",
        "float16",  # the free T4 has no bfloat16
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.9",
        *VARIANTS[variant],
    ]


def wait_until_healthy(server: subprocess.Popen[bytes], timeout: float = 900) -> None:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if server.poll() is not None:
            raise RuntimeError(f"the server exited with code {server.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5):
                return
        except OSError:
            time.sleep(5)
    raise TimeoutError("the server did not become healthy")


def answers(units: list[Unit], cache: Path) -> dict[str, dict[str, object]]:
    client = Client(BASE_URL, "casetune", cache, extra=NO_THINKING)
    with ThreadPoolExecutor(16) as pool:
        results = pool.map(lambda u: client.complete(u, []), units)
        return {u.unit_id: {"unit_id": u.unit_id, **r} for u, r in zip(units, results, strict=True)}


def clearcase_eval(args: argparse.Namespace) -> None:
    """ClearCase's own pipeline and scorer on its test cases: its rules, then the same run reading with CaseTune."""
    for name, url in (("rules", ""), ("casetune", BASE_URL)):
        out = args.out.resolve() / f"clearcase-{name}-test.json"
        command = [args.clearcase_python, "-m", "evals", "run", "--split", "test", "--ocr", "real", "--no-qa"]
        env = {**os.environ, "CASETUNE_URL": url, "PYTHONPATH": ""}
        subprocess.run([*command, "--out", str(out)], cwd=args.clearcase / "backend", env=env, check=True)


def measure(args: argparse.Namespace, merged: Path, variant: str, units: list[Unit]) -> None:
    server = subprocess.Popen(server_command(args.vllm_python, merged, variant))
    try:
        wait_until_healthy(server)
        with tempfile.TemporaryDirectory() as cache:
            predictions = answers(units, Path(cache))
        served = args.out / f"served-{variant}"
        served.mkdir(parents=True, exist_ok=True)
        (served / "test-large.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions.values()))
        result = benchmark(BASE_URL, "casetune", units[: args.requests], args.gpu_dollars_per_hour)
        result["variant"], result["metrics"] = variant, score(units, predictions, variant)["metrics"]
        version = [args.vllm_python, "-c", "import vllm, torch; print(vllm.__version__, torch.cuda.get_device_name(0))"]
        result["vllm_and_gpu"] = subprocess.run(version, capture_output=True, text=True).stdout.strip()
        (args.out / f"serving-{variant}.json").write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1), flush=True)
        if args.clearcase and variant == "fp16":
            clearcase_eval(args)
    finally:
        server.terminate()
        server.wait(timeout=120)


def export_gguf(merged: Path, out: Path) -> None:
    def sh(*command: str) -> None:
        subprocess.run(command, check=True)

    work = Path(tempfile.mkdtemp())
    repo, full = work / "llama.cpp", work / "model-f16.gguf"
    sh("git", "clone", "-q", "--depth", "1", LLAMA_CPP, str(repo))
    sh(sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece")
    sh(sys.executable, str(repo / "convert_hf_to_gguf.py"), str(merged), "--outtype", "f16", "--outfile", str(full))
    sh("cmake", "-S", str(repo), "-B", str(work / "build"), "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF")
    sh("cmake", "--build", str(work / "build"), "--target", "llama-quantize", "-j", "4")
    sh(str(work / "build" / "bin" / "llama-quantize"), str(full), str(out / "casetune-q4_k_m.gguf"), "Q4_K_M")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--units", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vllm-python", default=sys.executable)
    ap.add_argument("--requests", type=int, default=144)
    ap.add_argument("--gpu-dollars-per-hour", type=float, default=0.35)
    ap.add_argument("--gguf", action="store_true")
    ap.add_argument("--clearcase", type=Path, help="a ClearCase checkout with CaseTune support")
    ap.add_argument("--clearcase-python", default=sys.executable)
    args = ap.parse_args(argv)

    merged = Path(tempfile.mkdtemp()) / "merged"
    merge = [sys.executable, "-m", "casetune.serve.merge"]
    subprocess.run([*merge, "--model", args.model, "--adapter", args.adapter, "--out", str(merged)], check=True)
    args.out.mkdir(parents=True, exist_ok=True)
    units = read(args.units / "test-large.jsonl")
    if args.gguf:
        export_gguf(merged, args.out)  # first, so a vLLM problem does not lose it
    for variant in VARIANTS:
        measure(args, merged, variant, units)


if __name__ == "__main__":
    main()
