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


def test_request_builds_the_training_prompt() -> None:
    from casetune.gen.build import build_split
    from casetune.prompt import messages, request

    for unit in build_split("dev", 1)[:5]:
        assert request(unit.task, unit.text, unit.source_id, unit.page, unit.source_type) == messages(unit)


def test_model_card_reads_numbers_from_results() -> None:
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "model_card.py"
    spec = importlib.util.spec_from_file_location("model_card", path)
    assert spec and spec.loader
    card = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(card)
    text = card.card("keywords", "Qwen/Qwen3-4B", "user/casetune-test")
    assert text.startswith("---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3-4B")
    assert "| Case sources, unseen templates | 0.107 |" in text  # the keyword baseline's measured score
    assert "user/casetune-test-GGUF" in text


def test_hub_upload_matches_the_in_browser_demo(tmp_path: Path) -> None:
    import importlib.util
    import re

    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("push_hub", root / "scripts" / "push_hub.py")
    assert spec and spec.loader
    hub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hub)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    for f in hub.ADAPTER_FILES:
        (adapter / f).write_text("{}")
    gguf = tmp_path / "casetune-q4_k_m.gguf"
    gguf.write_bytes(b"GGUF")
    repo = "hmehta9911/casetune-qwen3-1.7b"
    uploads = hub.plan("keywords", "Qwen/Qwen3-1.7B", repo, adapter, gguf, tmp_path)
    assert {r for r, _, _ in uploads} == {repo, f"{repo}-GGUF"}
    page = (root / "site" / "try.html").read_text()
    demo_repo = re.search(r'params.get\("repo"\) \|\| "([^"]+)"', page)
    demo_file = re.search(r'params.get\("file"\) \|\| "([^"]+)"', page)
    assert demo_repo and demo_file
    assert (demo_repo[1], demo_file[1]) in {(r, remote) for r, _, remote in uploads}
