import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


finalize = load("finalize")


def job_folder(root: Path, history: list[dict[str, float]] | None = None, log_text: str | None = None) -> Path:
    (root / "adapter").mkdir(parents=True)
    (root / "adapter" / "adapter_model.safetensors").write_bytes(b"x")
    (root / "predictions").mkdir()
    for split in finalize.SPLITS:
        (root / "predictions" / f"{split}.jsonl").write_text(json.dumps({"unit_id": "u", "completion": "[]"}) + "\n")
    history = history if history is not None else [{"loss": 0.4, "grad_norm": 0.7}]
    (root / "sft_log.json").write_text(json.dumps({"history": history}))
    if log_text is not None:
        (root / "job.log").write_text(log_text)
    return root


def test_job_maps_to_system_name() -> None:
    assert finalize.system_for("sft-2b") == "sft-1.7b"
    assert finalize.system_for("grpo-2b-noground") == "grpo-1.7b-noground"
    assert finalize.system_for("grpo-4b") == "grpo-4b"
    with pytest.raises(SystemExit):
        finalize.system_for("nope")


def test_clean_folder_passes(tmp_path: Path) -> None:
    assert finalize.check_folder(job_folder(tmp_path / "ok", log_text="all done\n")) == []


def test_nan_log_is_rejected(tmp_path: Path) -> None:
    folder = job_folder(tmp_path / "nan", history=[{"loss": 0.4, "grad_norm": float("nan")}])
    assert any("NaN" in p for p in finalize.check_folder(folder))


def test_missing_split_and_adapter_are_rejected(tmp_path: Path) -> None:
    folder = job_folder(tmp_path / "gap")
    (folder / "predictions" / "contracts-test.jsonl").unlink()
    (folder / "adapter" / "adapter_model.safetensors").unlink()
    problems = finalize.check_folder(folder)
    assert any("contracts-test" in p for p in problems) and any("adapter" in p for p in problems)


def test_paused_marker_is_rejected_unless_allowed(tmp_path: Path) -> None:
    folder = job_folder(tmp_path / "paused", log_text="step 10\nPAUSED: time limit reached\n")
    assert any("PAUSED" in p for p in finalize.check_folder(folder))
    assert finalize.check_folder(folder, allow_paused=True) == []
    (folder / "job-status.json").write_text('{"finished": true}')  # paused once, then resumed and finished
    assert finalize.check_folder(folder) == []


def test_gate_floor_rule_reproduces_the_sft_floors() -> None:
    assert [finalize.floor(x) for x in (0.8371, 0.9895, 0.6291, 0.9161, 0.85, 1.0, 0.9972)] == [
        0.83, 0.98, 0.62, 0.91, 0.84, 0.99, 0.99,
    ]  # fmt: skip
    scores = {
        "test-large": {"grounded_f1": 0.8371, "citation_precision": 1.0, "json_validity": 0.9972},
        "dev": {"grounded_f1": 0.85},
    }
    assert finalize.floors(scores) == {
        "test-large": {"grounded_f1": 0.83, "citation_precision": 0.99, "json_validity": 0.99}
    }


def test_add_gates_keeps_other_entries(tmp_path: Path) -> None:
    gates = tmp_path / "gates.json"
    gates.write_text('{\n "_comment": "c",\n "test-large/a": {"grounded_f1": 0.5}\n}\n')
    finalize.add_gates(gates, "b", {"test-large": {"grounded_f1": 0.6}})
    assert json.loads(gates.read_text()) == {
        "_comment": "c",
        "test-large/a": {"grounded_f1": 0.5},
        "test-large/b": {"grounded_f1": 0.6},
    }
