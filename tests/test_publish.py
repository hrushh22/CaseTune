import importlib.util
import json
from pathlib import Path
from types import ModuleType

from casetune.gen.build import build_split, write
from casetune.prompt import answer


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ci_gate_catches_a_changed_number(tmp_path: Path) -> None:
    publish, rescore = load("publish_predictions"), load("rescore")
    units = build_split("test-large", cases=3)
    write(units, tmp_path / "test-large.jsonl")
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("".join(json.dumps({"unit_id": u.unit_id, "completion": answer(u)}) + "\n" for u in units))
    results = tmp_path / "results"
    publish.publish("gold", tmp_path / "test-large.jsonl", predictions, None, results)
    out = publish.publish("gold", tmp_path / "test-large.jsonl", predictions, 2, results)
    assert out.parent.name == "test-large@2"
    assert rescore.check(tmp_path, results) == []
    changed = json.loads(out.read_text())
    changed["metrics"]["grounded_f1"] = 0.5
    out.write_text(json.dumps(changed))
    assert len(rescore.check(tmp_path, results)) == 1


def test_training_log_becomes_a_tracked_run(tmp_path: Path) -> None:
    log = tmp_path / "grpo-2b" / "grpo_log.json"
    log.parent.mkdir()
    log.write_text(json.dumps({"model": "m", "ablate": None, "history": [{"step": 10, "reward": 0.5, "note": "x"}]}))
    name, params, history = load("log_mlflow").training_run(log)
    assert name == "grpo-2b-grpo" and params == {"model": "m", "stage": "grpo"}
    assert history == [(10, {"reward": 0.5})]
