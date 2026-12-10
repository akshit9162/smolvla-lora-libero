"""Versioned run configs rendered into exact lerobot-train / lerobot-eval commands."""

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

BASE_POLICY = "lerobot/smolvla_base"
# lerobot/libero: same 1,693 episodes as HuggingFaceVLA/libero, but MP4 (1.9 GB vs 69.9 GB),
# which fits Kaggle's disk. Revision pinned so results stay comparable if the Hub copy changes.
DATASET = "lerobot/libero"
DATASET_REVISION = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
SUITE = "libero_spatial"


@dataclass(frozen=True)
class RunConfig:
    name: str
    group: str
    lerobot_commit: str
    seed: int
    steps: int
    batch_size: int
    lr: float
    scheduler_decay_lr: float
    precision: Literal["fp32", "fp16", "bf16"]
    hub_repo: str
    save_freq: int
    peft_r: int | None = None
    peft_alpha: int | None = None


def load_config(path: Path) -> RunConfig:
    return RunConfig(**tomllib.loads(Path(path).read_text()))


def config_hash(cfg: RunConfig) -> str:
    return hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:8]


def render_train_cmd(cfg: RunConfig) -> list[str]:
    argv = [
        "lerobot-train",
        f"--policy.path={BASE_POLICY}",
        f"--dataset.repo_id={DATASET}",
        f"--dataset.revision={DATASET_REVISION}",
        "--dataset.video_backend=torchcodec",
        "--policy.input_features=null",
        "--policy.output_features=null",
        f"--policy.optimizer_lr={cfg.lr}",
        f"--policy.scheduler_decay_lr={cfg.scheduler_decay_lr}",
        "--env.type=libero",
        f"--env.task={SUITE}",
        f"--steps={cfg.steps}",
        f"--batch_size={cfg.batch_size}",
        f"--seed={cfg.seed}",
        f"--save_freq={cfg.save_freq}",
        "--env_eval_freq=0",  # evaluation is a separate, fixed-protocol step
        f"--output_dir=outputs/{cfg.name}-{config_hash(cfg)}",
        "--policy.push_to_hub=true",
        f"--policy.repo_id={cfg.hub_repo}",
    ]
    # lerobot-train takes precision from the accelerator; policy.use_amp only affects lerobot-eval.
    argv.append(f"--accelerator.mixed_precision={'no' if cfg.precision == 'fp32' else cfg.precision}")
    if cfg.peft_r is not None:
        argv += ["--peft.method_type=LORA", f"--peft.r={cfg.peft_r}", f"--peft.lora_alpha={cfg.peft_alpha}"]
    return argv


def render_eval_cmd(
    policy_path: str,
    seed: int,
    n_episodes: int = 10,
    n_action_steps: int | None = None,
    batch_size: int = 1,
    rename_map: dict[str, str] | None = None,
    env_type: str = "libero",
    task_ids: list[int] | None = None,
) -> list[str]:
    argv = [
        "lerobot-eval",
        f"--policy.path={policy_path}",
        f"--env.type={env_type}",
        f"--env.task={SUITE}",
        f"--eval.n_episodes={n_episodes}",
        f"--eval.batch_size={batch_size}",  # parallel envs per task
        f"--seed={seed}",
    ]
    if task_ids is not None:  # LIBERO-plus: registry indices of the sampled variants
        argv.append(f"--env.task_ids=[{','.join(map(str, task_ids))}]")
    if n_action_steps is not None:
        argv.append(f"--policy.n_action_steps={n_action_steps}")
    if rename_map:  # simulator camera keys -> the policy's own input names
        argv.append(f"--rename_map={json.dumps(rename_map)}")
    return argv


_GROUP_KEYS = ("steps", "batch_size", "seed", "precision")


def check_group(cfgs: list[RunConfig]) -> None:
    """Runs compared within one group must share compute budget, seed and precision."""
    by_group: dict[str, list[RunConfig]] = {}
    for c in cfgs:
        by_group.setdefault(c.group, []).append(c)
    for group, members in by_group.items():
        for key in _GROUP_KEYS:
            values = {getattr(c, key) for c in members}
            if len(values) > 1:
                raise ValueError(f"group {group!r}: runs differ in {key}: {sorted(map(str, values))}")
