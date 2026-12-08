import json
from pathlib import Path
from typing import Any

import pytest

from casetune.analysis import mistakes, report
from casetune.gen.build import build_split, write
from casetune.prompt import answer
from casetune.schema import Item
from casetune.serve.benchmark import benchmark, cost_per_case

UNITS = build_split("test-large", 2)


def test_every_mistake_gets_a_category() -> None:
    unit = next(u for u in UNITS if len(u.gold) >= 3)
    first, second = unit.gold[0], unit.gold[1]
    bad = [
        Item(first.field, first.value, "not in this source", unit.source_id, unit.page),
        Item(second.field, "999999", second.quote, unit.source_id, unit.page),
    ]
    found = [c for c, _ in mistakes(unit, json.dumps([i.to_dict() for i in bad]))]
    assert {"quote_not_in_source", "wrong_value", "missed"} <= set(found)
    assert mistakes(unit, "oops")[0][0] == "invalid_json"
    assert mistakes(unit, answer(unit)) == []
    result = report(UNITS, {u.unit_id: "[]" for u in UNITS}, worst=3)
    assert len(result["worst"]) == 3 and set(result["mistakes_by_category"]) == {"missed"}


def test_benchmark_and_cost() -> None:
    def transport(url: str, headers: dict[str, str], body: bytes) -> dict[str, Any]:
        return {"choices": [{"message": {"content": "[]"}}], "usage": {"completion_tokens": 10}}

    result = benchmark("http://x/v1", "m", UNITS[:20], 0.36, transport)
    assert [level["concurrency"] for level in result["levels"]] == [1, 4, 16]
    assert cost_per_case(requests_per_s=1.0, gpu_dollars_per_hour=3.6, sources_per_case=18) == 0.018


def test_holdout_is_scored_once(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("h", Path(__file__).parents[1] / "scripts" / "score_holdout.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    write(UNITS, tmp_path / "u.jsonl")
    predictions = tmp_path / "p.jsonl"
    predictions.write_text("".join(json.dumps({"unit_id": u.unit_id, "completion": answer(u)}) + "\n" for u in UNITS))
    args = ["--units", str(tmp_path / "u.jsonl"), "--system", f"gold={predictions}"]
    module.main(args, root=tmp_path)
    with pytest.raises(SystemExit, match="already scored"):
        module.main(args, root=tmp_path)
