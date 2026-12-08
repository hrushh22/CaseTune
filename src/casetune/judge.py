"""Checks the one soft rule in the scorer: when do two wordings of a free-text value mean the same thing?

    python -m casetune.judge sample --units data/units/test-large.jsonl --predictions runs/x.jsonl
    python -m casetune.judge ask                  # an LLM judges the same pairs (needs a key the first time)
    python -m casetune.judge agreement            # Cohen's kappa of scorer and judge against reviewed labels

`sample` writes evals/judge/pairs.json. A person labels the pairs on site/review.html without seeing either
automatic verdict, and saves the file as evals/judge/labels.json: {"<pair id>": true | false}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from .api import Client, QuotaExhausted
from .gen.build import read
from .metrics import parse_items, to_items
from .schema import FIELDS, Unit
from .values import normalize, same_value

FOLDER = Path("evals/judge")
BANDS = ((0, 50), (50, 65), (65, 75), (75, 85), (85, 100))  # similarity bands around the scorer's threshold of 75
INSTRUCTIONS = (
    "Two systems extracted the value of one field from a document. Decide whether the PREDICTED value states the "
    "same fact as the REFERENCE value. Different wording, word order or OCR spacing is the same fact. A different "
    "body part, side, procedure, event or condition, or a fragment that drops an important detail, is not. "
    "Answer with one word: SAME or DIFFERENT."
)


def similarity(a: str, b: str) -> float:
    return float(fuzz.token_sort_ratio(normalize("text", a), normalize("text", b)))


def candidates(units: Sequence[Unit], predictions: dict[str, str]) -> list[dict[str, Any]]:
    """Every (predicted, reference) pair of a free-text field on one source, identical wordings left out."""
    out: dict[str, dict[str, Any]] = {}
    for u in units:
        for p in to_items(parse_items(predictions.get(u.unit_id, "")) or []):
            if FIELDS[p.field][0] != "text":
                continue
            for g in u.gold:
                if g.field != p.field or normalize("text", p.value) == normalize("text", g.value):
                    continue
                key = hashlib.sha256(f"{p.field}|{p.value}|{g.value}".encode()).hexdigest()[:12]
                out[key] = {
                    "id": key,
                    "field": p.field,
                    "predicted": p.value,
                    "reference": g.value,
                    "source": u.text,
                    "similarity": round(similarity(p.value, g.value), 1),
                }
    return list(out.values())


def stratified(pairs: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """The same pairs every time, spread over the similarity bands so the hard cases are covered."""
    bands = [
        sorted((p for p in pairs if low <= p["similarity"] < high or (high == 100 == p["similarity"])), key=_id)
        for low, high in BANDS
    ]
    chosen: list[dict[str, Any]] = []
    while len(chosen) < count and any(bands):
        for band in bands:
            if band and len(chosen) < count:
                chosen.append(band.pop(0))
    return sorted(chosen, key=_id)  # shuffled by hash: the order says nothing about the scorer's verdict


def _id(pair: dict[str, Any]) -> str:
    return str(pair["id"])


def kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa for two raters with yes/no answers."""
    if len(a) != len(b) or not a:
        raise ValueError("need two non-empty lists of equal length")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    expected = (sum(a) / n) * (sum(b) / n) + (1 - sum(a) / n) * (1 - sum(b) / n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def question(pair: dict[str, Any]) -> str:
    return f"FIELD: {pair['field']}\nREFERENCE: {pair['reference']}\nPREDICTED: {pair['predicted']}"


def agreement(pairs: list[dict[str, Any]], labels: dict[str, bool], judged: dict[str, bool]) -> dict[str, float | int]:
    known = [p for p in pairs if p["id"] in labels]
    human = [labels[p["id"]] for p in known]
    scorer = [same_value("text", p["predicted"], p["reference"]) for p in known]
    out: dict[str, float | int] = {
        "pairs": len(known),
        "scorer_agreement": round(sum(x == y for x, y in zip(human, scorer, strict=True)) / len(known), 4),
        "scorer_kappa": round(kappa(human, scorer), 4),
    }
    if all(p["id"] in judged for p in known):
        model = [judged[p["id"]] for p in known]
        out["judge_agreement"] = round(sum(x == y for x, y in zip(human, model, strict=True)) / len(known), 4)
        out["judge_kappa"] = round(kappa(human, model), 4)
    return out


def _load(name: str) -> Any:
    return json.loads((FOLDER / name).read_text(encoding="utf-8"))


def _save(name: str, data: Any) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["sample", "ask", "agreement"])
    ap.add_argument("--units", type=Path)
    ap.add_argument("--predictions", type=Path, action="append", default=[])
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--base-url", default="https://api.groq.com/openai/v1")
    args = ap.parse_args(argv)

    if args.command == "sample":
        units = read(args.units)
        found: dict[str, dict[str, Any]] = {}
        for path in args.predictions:
            rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
            for pair in candidates(units, {r["unit_id"]: r["completion"] for r in rows}):
                found[pair["id"]] = pair
        chosen = stratified(list(found.values()), args.count)
        _save("pairs.json", chosen)
        print(f"{len(chosen)} of {len(found)} pairs written")
    elif args.command == "ask":
        client = Client(
            args.base_url,
            args.model,
            Path("results/cache/judge"),
            key_env="GROQ_API_KEY",
            min_interval=3.0,
            extra={"reasoning_effort": "none"},
        )
        verdicts = {}
        try:
            for pair in _load("pairs.json"):
                answer = client.chat(
                    [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": question(pair)}]
                )["completion"]
                verdicts[pair["id"]] = answer.strip().upper().startswith("SAME")
        except QuotaExhausted as e:
            print(f"daily limit reached: {e}")
        _save("judge.json", verdicts)
        print(f"{len(verdicts)} verdicts")
    else:
        judged = _load("judge.json") if (FOLDER / "judge.json").exists() else {}
        result = agreement(_load("pairs.json"), _load("labels.json"), judged)
        _save("agreement.json", result)
        print(result)


if __name__ == "__main__":
    main()
