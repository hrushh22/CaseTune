"""Latency and throughput of an OpenAI-compatible server under 1, 4 and 16 concurrent requests.

    python -m casetune.serve.benchmark --base-url http://127.0.0.1:8000/v1 --model casetune \
        --units data/units/test-large.jsonl --gpu-dollars-per-hour 0.35 --out results/serving/t4.json

The GPU price is an input (a rental list price for the same card), used only for the cost estimate.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..api import Client, Transport, _http
from ..gen.build import read
from ..report import percentile
from ..schema import Unit

CONCURRENCY = (1, 4, 16)
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}  # as in training


def run_level(client: Client, units: list[Unit], concurrency: int) -> dict[str, Any]:
    start = time.monotonic()
    with ThreadPoolExecutor(concurrency) as pool:
        results = list(pool.map(lambda u: client.complete(u, []), units))
    wall = time.monotonic() - start
    seconds = [r["seconds"] for r in results]
    tokens = sum(r.get("completion_tokens") or 0 for r in results)
    return {
        "concurrency": concurrency,
        "requests": len(units),
        "latency_p50_s": percentile(seconds, 0.5),
        "latency_p95_s": percentile(seconds, 0.95),
        "requests_per_s": round(len(units) / wall, 3),
        "output_tokens_per_s": round(tokens / wall, 1),
    }


def cost_per_case(requests_per_s: float, gpu_dollars_per_hour: float, sources_per_case: float) -> float:
    return round(sources_per_case / requests_per_s * gpu_dollars_per_hour / 3600, 6)


def benchmark(
    base_url: str,
    model: str,
    units: list[Unit],
    price: float,
    transport: Transport = _http,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    levels = []
    for concurrency in CONCURRENCY:
        with tempfile.TemporaryDirectory() as fresh:  # a cached answer would not be a measurement
            client = Client(base_url, model, Path(fresh), transport=transport, extra=extra or NO_THINKING)
            levels.append(run_level(client, units, concurrency))
    per_case = len(units) / len({u.case_id for u in units})
    best = max(level["requests_per_s"] for level in levels)
    return {
        "model": model,
        "gpu_dollars_per_hour": price,
        "levels": levels,
        "dollars_per_case": cost_per_case(best, price, per_case),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--units", type=Path, required=True)
    ap.add_argument("--requests", type=int, default=144)
    ap.add_argument("--gpu-dollars-per-hour", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    result = benchmark(args.base_url, args.model, read(args.units)[: args.requests], args.gpu_dollars_per_hour)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
