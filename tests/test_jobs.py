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


def test_sft_can_continue_from_a_checkpoint(tmp_path: Path) -> None:
    name, sources, steps = job.plan("sft", "m", "4b", None)
    job.write_job(tmp_path, name, sources, steps, "abc123", resume="u/ckpt")
    text = (tmp_path / "job.py").read_text()
    compile(text, name, "exec")
    assert json.loads((tmp_path / "kernel-metadata.json").read_text())["dataset_sources"] == ["u/ckpt"]
    assert "trainer_state.json" in text and "checkpoint-{step}" in text


def test_every_step_stops_before_kaggle_does(tmp_path: Path) -> None:
    name, sources, steps = job.plan("predict", "m", "2b", None)
    job.write_job(tmp_path, name, sources, steps, "abc123")
    text = (tmp_path / "job.py").read_text()
    assert "timeout=" in text and job.BUDGET_HOURS < 12
    assert json.loads((tmp_path / "kernel-metadata.json").read_text())["dataset_sources"] == []


def test_a_run_can_end_before_the_gpu_quota_does(tmp_path: Path) -> None:
    name, sources, steps = job.plan("sft", "m", "4b", None)
    job.write_job(tmp_path, name, sources, steps, "abc123", hours=3.75)
    text = (tmp_path / "job.py").read_text()
    assert "13500.0" in text  # 3.75 hours in seconds
    assert "CASETUNE_STOP_AT" in text and "e.returncode != PAUSED" in text
    compile(text, "job.py", "exec")


def test_grpo_can_continue_from_the_latest_checkpoint(tmp_path: Path) -> None:
    name, sources, steps = job.plan("grpo", "m", "4b", None)
    job.write_job(tmp_path, name, sources, steps, "abc123", resume="u/grpo-ckpt", hours=6)
    text = (tmp_path / "job.py").read_text()
    compile(text, name, "exec")
    assert json.loads((tmp_path / "kernel-metadata.json").read_text())["dataset_sources"] == ["u/grpo-ckpt"]
    assert 'max((json.loads(p.read_text())["global_step"], p)' in text


def test_the_serving_rehearsal_runs_on_a_cpu_without_vllm(tmp_path: Path) -> None:
    name, sources, steps = job.plan("servecheck", "m", "2b", None)
    assert sources[-1].endswith("casetune-sft-2b") and "--no-vllm" in steps[0][1]
    job.write_job(tmp_path, name, sources, steps, "abc123", gpu=False)
    assert json.loads((tmp_path / "kernel-metadata.json").read_text())["enable_gpu"] is False
    compile((tmp_path / "job.py").read_text(), name, "exec")


def test_a_job_can_run_on_another_machine_and_restart(tmp_path: Path) -> None:
    name, sources, steps = job.plan("grpo", "m", "2b", None)
    job.write_job(tmp_path, name, sources, steps, "abc123", hours=3.5)
    text = (tmp_path / "job.py").read_text()
    compile(text, name, "exec")
    assert 'os.environ.get("CASETUNE_INPUT", "/kaggle/input")' in text  # Kaggle's folders unless told otherwise
    assert 'os.environ.get("CASETUNE_WORK", "/kaggle/working")' in text
    assert 'Path(WORK, "adapter", "adapter_config.json").exists()' in text  # finished training is not redone
    assert "job-status.json" in text
    assert 'os.environ.get("CASETUNE_HOURS"' in text  # a machine with shorter sessions sets its own budget


def test_a_lightning_run_fits_in_a_free_session() -> None:
    spec = importlib.util.spec_from_file_location(
        "lightning_job", Path(__file__).parents[1] / "scripts" / "lightning_job.py"
    )
    assert spec and spec.loader
    lightning = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lightning)  # needs no lightning-sdk until a run starts
    assert lightning.SESSION_HOURS == 4.0


def test_the_studio_chain_script_parses_and_reads_each_jobs_file() -> None:
    import subprocess

    script = Path(__file__).parents[1] / "scripts" / "lightning_chain.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    text = script.read_text()
    assert '"$SRC/jobs/$job.py"' in text and "CASETUNE_HOURS=" in text and "on_start.sh" in text


def test_a_serving_rerun_redoes_only_the_parts_that_failed(tmp_path: Path) -> None:
    from casetune.serve.run import done_before

    for name in ("casetune-q4_k_m.gguf", "serving-fp16.json"):
        (tmp_path / name).write_text("{}")
    assert done_before(tmp_path, "GGUF export", clearcase=False)
    assert done_before(tmp_path, "vLLM fp16", clearcase=False)
    assert not done_before(tmp_path, "vLLM fp16", clearcase=True)  # its ClearCase run is still missing
    (tmp_path / "clearcase-casetune-test.json").write_text("{}")
    assert done_before(tmp_path, "vLLM fp16", clearcase=True)
    assert not done_before(tmp_path, "vLLM 4bit", clearcase=True)


def test_serving_installs_the_4bit_plugin_and_a_tested_vllm(tmp_path: Path) -> None:
    name, sources, steps = job.plan("serve", "m", "2b", None)
    job.write_job(tmp_path, name, sources, steps, "abc123")
    text = (tmp_path / "job.py").read_text()
    # vLLM 0.35 moved bitsandbytes into a plugin
    assert 'vllm = ["vllm==0.35.0", "vllm-bnb-plugin", "bitsandbytes"]' in text


def test_clearcase_can_run_again_alone_with_the_grpo_model(tmp_path: Path) -> None:
    name, sources, steps = job.plan("clearcase", "m", "2b", None)
    assert name == "casetune-clearcase-2b" and sources[-1].endswith("casetune-grpo-2b")
    assert "--only-clearcase" in steps[0][1] and "--gguf" not in steps[0][1]
    job.write_job(tmp_path, name, sources, steps, "abc123")
    compile((tmp_path / "job.py").read_text(), name, "exec")


def test_the_lightning_chain_takes_its_job_list_and_updates_from_the_drive() -> None:
    script = (Path(__file__).parents[1] / "scripts" / "lightning_chain.sh").read_text()
    assert '"$SRC/jobs.txt"' in script and 'cmp -s "$SRC/lightning_chain.sh"' in script
    assert "clearcase-*) adapter=$HERE/${job/clearcase/grpo}/work/adapter" in script


def test_predict_job_can_use_a_custom_adapter_dataset(tmp_path: Path) -> None:
    name, sources, steps = job.plan("predict", "m", "2b", None)
    sources2, datasets = job.from_dataset(sources, "u/casetune-grpo-2b-noground-adapter", "2b")
    assert f"{job.USER}/casetune-sft-2b" not in sources2
    assert datasets == ["u/casetune-grpo-2b-noground-adapter"]
    job.write_job(tmp_path, name, sources2, steps, "abc123", datasets=datasets)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["u/casetune-grpo-2b-noground-adapter"]
    assert "{adapter}" in steps[0][1]
    compile((tmp_path / "job.py").read_text(), name, "exec")


def test_from_dataset_is_a_noop_without_sft_dataset() -> None:
    _, sources, _ = job.plan("grpo", "m", "4b", None)
    assert job.from_dataset(sources, None, "4b") == (sources, [])
