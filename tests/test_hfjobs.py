import importlib.util
import json
from pathlib import Path

from vlaexp.config import RunConfig, render_train_cmd
from vlaexp.launch import build_hf_job

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_kernel", ROOT / "kaggle" / "run_kernel.py")
run_kernel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_kernel)

CFG = RunConfig(
    name="a_default", group="abc", lerobot_commit="abc123", seed=1000, steps=13500, batch_size=64,
    lr=1e-4, scheduler_decay_lr=2.5e-6, precision="bf16", hub_repo="user/smolvla-a-default", save_freq=2000,
)


def _plan(job) -> dict:
    line = next(l for l in job.script.read_text().splitlines() if l.startswith("PLAN = "))
    return json.loads(line.removeprefix("PLAN = "))


def test_train_job_on_a100_with_tmp_paths(tmp_path: Path):
    job = build_hf_job(CFG, "train", tmp_path, stage="train_a", results_repo="user/res")
    assert (job.flavor, job.timeout) == ("a100-large", "2h")
    plan = _plan(job)
    assert plan["output_dir"].startswith("/tmp/work/outputs/a_default-")
    assert plan["out_root"] == "/tmp/work/out" and plan["stage"] == "train_a"
    assert plan["results_repo"] == "user/res"
    assert "huggingface_hub" in job.script.read_text().split("PLAN = ")[0]  # PEP 723 deps for `uv run`


def test_eval_job_on_l4_with_batched_envs(tmp_path: Path):
    job = build_hf_job(CFG, "eval", tmp_path, stage="eval_a", results_repo="user/res",
                       policy_path="user/smolvla-a-default", n_action_steps=1)
    assert job.flavor == "l4x1"
    argv = _plan(job)["eval_argv"]
    assert "--eval.batch_size=10" in argv and "--policy.n_action_steps=1" in argv


def test_smoke_probes_large_bf16_batches_first(tmp_path: Path):
    job = build_hf_job(CFG, "smoke", tmp_path, stage="smoke", results_repo="user/res")
    assert _plan(job)["probe"][0] == [64, "bf16"]


def test_bf16_reaches_accelerator():
    assert "--accelerator.mixed_precision=bf16" in render_train_cmd(CFG)


def test_token_prefers_environment(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "from-env")
    assert run_kernel.hf_token() == "from-env"


def test_parity_eval_maps_libero_cameras(tmp_path: Path):
    from vlaexp.pipeline import LIBERO_TO_SMOLVLA, STAGES

    parity = next(s for s in STAGES if s.name == "parity")
    job = build_hf_job(CFG, "eval", tmp_path, stage="parity", results_repo="user/res", policy_path=parity.policy,
                       n_action_steps=1, rename_map=parity.rename_map)
    flag = next(a for a in _plan(job)["eval_argv"] if a.startswith("--rename_map="))
    assert json.loads(flag.split("=", 1)[1]) == LIBERO_TO_SMOLVLA == {
        "observation.images.image": "observation.images.camera1",
        "observation.images.image2": "observation.images.camera2",
    }
