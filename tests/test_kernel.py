import importlib.util
import json
from pathlib import Path

from vlaexp.config import RunConfig
from vlaexp.launch import build_kernel

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_kernel", ROOT / "kaggle" / "run_kernel.py")
run_kernel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_kernel)

CFG = RunConfig(
    name="smoke", group="smoke", lerobot_commit="abc123", seed=1000, steps=200, batch_size=8,
    lr=1e-4, scheduler_decay_lr=2.5e-6, precision="fp32", hub_repo="user/smoke", save_freq=100,
)


def test_steps_per_sec_from_lerobot_log():
    log = "INFO step:100 smpl:800 ep:1 epch:0.01 loss:0.512 grdn:3.1 lr:1.0e-04 updt_s:0.450 data_s:0.050\n" * 3
    assert abs(run_kernel.steps_per_sec(log) - 2.0) < 1e-9


def test_steps_per_sec_none_without_step_lines():
    assert run_kernel.steps_per_sec("nothing here") is None


def test_with_overrides_replaces_existing_flag():
    argv = ["lerobot-train", "--steps=200", "--batch_size=8"]
    assert run_kernel.with_overrides(argv, {"--steps": "20", "--policy.use_amp": "true"}) == [
        "lerobot-train", "--steps=20", "--batch_size=8", "--policy.use_amp=true",
    ]


def test_build_kernel_writes_gpu_metadata_and_plan(tmp_path: Path):
    kdir = build_kernel(CFG, "train", tmp_path, kaggle_user="someone")
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    assert meta["id"] == "someone/smolvla-smoke-train"
    assert meta["enable_gpu"] is True and meta["enable_internet"] is True
    assert meta["code_file"] == "run_kernel.py"
    plan = json.loads((kdir / "plan.json").read_text()) if (kdir / "plan.json").exists() else None
    script = (kdir / "run_kernel.py").read_text()
    assert plan is None and "__PLAN__" not in script  # plan is baked into the script
    baked = run_kernel_plan(script)
    assert baked["mode"] == "train" and baked["lerobot_commit"] == "abc123"
    assert baked["train_argv"][0] == "lerobot-train"
    assert baked["output_dir"].startswith("outputs/smoke-")


def test_build_kernel_eval_requires_policy(tmp_path: Path):
    import pytest

    with pytest.raises(ValueError):
        build_kernel(CFG, "eval", tmp_path, kaggle_user="someone")


def run_kernel_plan(script: str) -> dict:
    line = next(l for l in script.splitlines() if l.startswith("PLAN = "))
    return json.loads(line[len("PLAN = "):])


def test_resume_argv_keeps_step_target():
    argv = ["lerobot-train", "--steps=200", "--batch_size=8"]
    assert run_kernel.resume_argv(argv, Path("/x/train_config.json")) == [
        "lerobot-train", "--config_path=/x/train_config.json", "--resume=true", "--steps=200",
    ]


def test_build_kernel_refuses_unset_step_budget(tmp_path: Path):
    import pytest
    from dataclasses import replace

    with pytest.raises(ValueError, match="steps"):
        build_kernel(replace(CFG, steps=0), "train", tmp_path, kaggle_user="someone")
