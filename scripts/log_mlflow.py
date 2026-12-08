"""Loads training logs and result files into a local MLflow store, one run per training job and per scored system.

    uv run --group tracking python scripts/log_mlflow.py --logs runs/sft-2b/sft_log.json
    uv run --group tracking mlflow ui --backend-store-uri sqlite:///mlflow.db   # needs the full mlflow package

The training jobs run on free notebooks that cannot reach a tracking server, so they write JSON logs and this
imports them. Rebuilding the store from the same files gives the same runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

STORE = "sqlite:///mlflow.db"


def training_run(path: Path) -> tuple[str, dict[str, Any], list[tuple[int, dict[str, float]]]]:
    """(name, parameters, [(step, metrics)]) from a sft_log.json or grpo_log.json."""
    log = json.loads(path.read_text(encoding="utf-8"))
    kind = path.stem.removesuffix("_log")
    name = f"{path.parent.name}-{kind}"
    params = {k: v for k, v in log.items() if k not in ("history", "metrics") and v is not None}
    history = []
    for row in log["history"]:
        values = {k: float(v) for k, v in row.items() if k != "step" and isinstance(v, int | float)}
        history.append((int(row.get("step", 0)), values))
    return name, {**params, "stage": kind}, history


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, action="append", default=[])
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()

    import mlflow

    mlflow.set_tracking_uri(STORE)
    mlflow.set_experiment("training")
    for path in args.logs:
        name, params, history = training_run(path)
        with mlflow.start_run(run_name=name):
            mlflow.log_params(params)
            for step, values in history:
                mlflow.log_metrics(values, step=step)
    mlflow.set_experiment("evaluation")
    for path in sorted(args.results.glob("*/*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if "system" not in result:
            continue
        with mlflow.start_run(run_name=f"{result['split']}/{result['system']}"):
            mlflow.log_params({k: result[k] for k in ("system", "split", "sources", "cases")})
            mlflow.log_metrics(result["metrics"])
            mlflow.log_artifact(str(path))
    print(f"written to {STORE}")


if __name__ == "__main__":
    main()
