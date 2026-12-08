import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("kaggle_job", Path(__file__).parents[1] / "scripts" / "kaggle_job.py")
assert spec and spec.loader
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)


def test_every_job_renders_valid_python(tmp_path: Path) -> None:
    for kind, ablate in (
        ("baseline", None),
        ("sft", None),
        ("probe", None),
        ("predict", None),
        ("grpo", None),
        ("grpo", "grounding"),
    ):
        name, sources, steps = job.plan(kind, "Qwen/Qwen3-4B", "4b", ablate)
        job.write_job(tmp_path / name, name, sources, steps, "abc123")
        compile((tmp_path / name / "job.py").read_text(), name, "exec")
        meta = json.loads((tmp_path / name / "kernel-metadata.json").read_text())
        assert meta["kernel_sources"][0] == job.DATA_JOB
    assert sources[1].endswith("casetune-sft-4b") and name.endswith("noground")


def test_predict_job_reads_the_sft_adapter() -> None:
    name, sources, steps = job.plan("predict", "m", "2b", None)
    assert name == "casetune-sft-2b-predict" and sources[-1].endswith("casetune-sft-2b")
    assert "{adapter}" in steps[0][1]


def test_holdout_is_never_predicted_by_a_training_job() -> None:
    assert not any("holdout" in split for split in job.SPLITS)


def test_serving_job_reads_the_grpo_adapter() -> None:
    name, sources, steps = job.plan("serve", "m", "4b", None)
    assert name == "casetune-serve-4b" and sources[-1].endswith("casetune-grpo-4b")
    assert steps[0][0] == "casetune.serve.run"
