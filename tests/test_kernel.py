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
    name="smoke",
    group="smoke",
    lerobot_commit="abc123",
    seed=1000,
    steps=200,
    batch_size=8,
    lr=1e-4,
    scheduler_decay_lr=2.5e-6,
    precision="fp32",
    hub_repo="user/smoke",
    save_freq=100,
)


def test_steps_per_sec_from_lerobot_log():
    # I2: LeRobot's meter order is loss grdn lr data_s prep_s updt_s step_s smp/s mem_gb.
    log = (
        "INFO step:10 smpl:80 ep:0 epch:0.00 loss:0.512 grdn:3.100 lr:1.0e-04 data_s:0.050 "
        "prep_s:0.010 updt_s:0.440 step_s:0.500 smp/s:16.0 mem_gb:9.8\n"
    ) * 3
    assert abs(run_kernel.steps_per_sec(log) - 2.0) < 1e-9
    assert run_kernel.peak_mem_gb(log) == 9.8


def test_steps_per_sec_none_without_step_lines():
    assert run_kernel.steps_per_sec("nothing here") is None


def test_with_overrides_replaces_existing_flag():
    argv = ["lerobot-train", "--steps=200", "--batch_size=8"]
    assert run_kernel.with_overrides(argv, {"--steps": "20", "--policy.use_amp": "true"}) == [
        "lerobot-train",
        "--steps=20",
        "--batch_size=8",
        "--policy.use_amp=true",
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
    assert baked["output_dir"].startswith("/kaggle/tmp/outputs/smoke-")


def test_build_kernel_eval_requires_policy(tmp_path: Path):
    import pytest

    with pytest.raises(ValueError):
        build_kernel(CFG, "eval", tmp_path, kaggle_user="someone")


def run_kernel_plan(script: str) -> dict:
    line = next(ln for ln in script.splitlines() if ln.startswith("PLAN = "))
    return json.loads(line[len("PLAN = ") :])


def test_resume_argv_keeps_step_target():
    argv = ["lerobot-train", "--steps=200", "--batch_size=8"]
    assert run_kernel.resume_argv(argv, Path("/x/train_config.json")) == [
        "lerobot-train",
        "--config_path=/x/train_config.json",
        "--resume=true",
        "--steps=200",
    ]


def test_build_kernel_refuses_unset_step_budget(tmp_path: Path):
    from dataclasses import replace

    import pytest

    with pytest.raises(ValueError, match="steps"):
        build_kernel(replace(CFG, steps=0), "train", tmp_path, kaggle_user="someone")


def test_install_checkpoint_creates_step_dir_and_symlink(tmp_path: Path):
    # C2: a downloaded `last` must become checkpoints/<padded step> + a `last` symlink, as LeRobot expects.
    src = tmp_path / "download" / "checkpoints" / "last"
    (src / "training_state").mkdir(parents=True)
    (src / "training_state" / "training_step.json").write_text(json.dumps({"step": 2000}))
    (src / "pretrained_model").mkdir()
    (src / "pretrained_model" / "train_config.json").write_text("{}")
    ckpts = tmp_path / "out" / "checkpoints"
    cfg = run_kernel.install_checkpoint(src, ckpts, total_steps=30000)
    assert (ckpts / "002000").is_dir() and not (ckpts / "002000").is_symlink()
    assert (ckpts / "last").is_symlink() and (ckpts / "last").resolve() == (ckpts / "002000").resolve()
    assert cfg == ckpts / "last" / "pretrained_model" / "train_config.json"
    # LeRobot later replaces `last` only if it is a symlink: simulate its next save.
    (ckpts / "004000").mkdir()
    (ckpts / "last").unlink()
    (ckpts / "last").symlink_to("004000")


def test_prune_keeps_only_last_target(tmp_path: Path):
    # I3: LeRobot never prunes step dirs; keep only the one `last` points to.
    ckpts = tmp_path / "checkpoints"
    for step in ("002000", "004000", "006000"):
        (ckpts / step).mkdir(parents=True)
    (ckpts / "last").symlink_to("006000")
    run_kernel.prune_checkpoints(ckpts)
    assert sorted(p.name for p in ckpts.iterdir()) == ["006000", "last"]


def test_build_kernel_pins_t4_and_keys_mirror_on_config(tmp_path: Path):
    from vlaexp.config import config_hash

    kdir = build_kernel(CFG, "train", tmp_path, kaggle_user="someone")
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    assert meta["machine_shape"] == "NvidiaTeslaT4"  # I6
    plan = run_kernel_plan((kdir / "run_kernel.py").read_text())
    assert plan["mirror_repo"] == f"user/smoke-ckpt-{config_hash(CFG)}"  # I4
    assert plan["output_dir"].startswith("/kaggle/tmp/outputs/smoke-")  # I3: not /kaggle/working
    assert f"--output_dir={plan['output_dir']}" in plan["train_argv"]


def test_missing_checkpoint_errors_are_only_not_found():
    # I5: only "repo/file absent" may mean "start fresh"; anything else must propagate.
    names = {e.__name__ for e in run_kernel.NOT_FOUND_ERRORS()}
    assert names == {"RepositoryNotFoundError", "EntryNotFoundError"}
