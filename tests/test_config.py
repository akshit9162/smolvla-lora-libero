from dataclasses import replace
from pathlib import Path

import pytest

from vlaexp.config import RunConfig, check_group, config_hash, load_config, render_eval_cmd, render_train_cmd

BASE = RunConfig(
    name="a",
    group="abc",
    lerobot_commit="deadbeef",
    seed=1000,
    steps=100,
    batch_size=8,
    lr=1e-4,
    scheduler_decay_lr=2.5e-6,
    precision="fp32",
    peft_r=None,
    peft_alpha=None,
    hub_repo="user/run-a",
    save_freq=50,
)


def test_lora_flags_present():
    argv = render_train_cmd(replace(BASE, peft_r=8, peft_alpha=8))
    assert "--peft.method_type=LORA" in argv
    assert "--peft.r=8" in argv and "--peft.lora_alpha=8" in argv


def test_no_peft_flags_for_default():
    assert not any(a.startswith("--peft") for a in render_train_cmd(BASE))


def test_train_cmd_pins_dataset_env_and_output():
    argv = render_train_cmd(BASE)
    assert argv[0] == "lerobot-train"
    for flag in (
        "--policy.path=lerobot/smolvla_base",
        "--dataset.repo_id=lerobot/libero",  # 1.9 GB MP4; HuggingFaceVLA/libero is 69.9 GB
        "--dataset.revision=a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4",
        "--dataset.video_backend=torchcodec",
        "--env.type=libero",
        "--env.task=libero_spatial",
        "--steps=100",
        "--batch_size=8",
        "--seed=1000",
        "--policy.repo_id=user/run-a",
        "--env_eval_freq=0",  # C1: TrainPipelineConfig has env_eval_freq, not eval_freq
    ):
        assert flag in argv
    assert f"--output_dir=outputs/a-{config_hash(BASE)}" in argv


def test_hash_stable_and_sensitive():
    assert config_hash(BASE) == config_hash(replace(BASE))
    assert config_hash(BASE) != config_hash(replace(BASE, seed=1))
    assert len(config_hash(BASE)) == 8


def test_check_group_rejects_mismatched_steps():
    with pytest.raises(ValueError, match="steps"):
        check_group([BASE, replace(BASE, name="b", steps=200)])


def test_check_group_ignores_other_groups():
    check_group([BASE, replace(BASE, name="x", group="other", steps=5)])


def test_eval_cmd_action_steps():
    argv = render_eval_cmd("user/run-a", seed=0, n_action_steps=10)
    assert argv[0] == "lerobot-eval"
    assert "--policy.n_action_steps=10" in argv
    assert "--eval.n_episodes=10" in argv and "--seed=0" in argv


def test_load_config_roundtrip(tmp_path: Path):
    p = tmp_path / "a.toml"
    p.write_text(
        'name = "a"\ngroup = "abc"\nlerobot_commit = "deadbeef"\nseed = 1000\nsteps = 100\n'
        'batch_size = 8\nlr = 1e-4\nscheduler_decay_lr = 2.5e-6\nprecision = "fp32"\n'
        'hub_repo = "user/run-a"\nsave_freq = 50\n'
    )
    assert load_config(p) == BASE


def test_fp16_uses_accelerator_mixed_precision():
    # I1: lerobot-train ignores policy.use_amp; precision comes from the accelerator config.
    fp16 = render_train_cmd(replace(BASE, precision="fp16"))
    assert "--accelerator.mixed_precision=fp16" in fp16
    assert not any(a.startswith("--policy.use_amp") for a in fp16)
    assert "--accelerator.mixed_precision=no" in render_train_cmd(BASE)


def test_no_unknown_eval_freq_flag():
    assert not any(a.startswith("--eval_freq") for a in render_train_cmd(BASE))
