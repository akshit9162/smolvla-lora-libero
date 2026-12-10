"""Build the job for one run: a Kaggle kernel directory, or a Hugging Face Jobs uv script."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from vlaexp.config import RunConfig, config_hash, render_eval_cmd, render_train_cmd

KERNEL_SRC = Path(__file__).resolve().parents[2] / "kaggle" / "run_kernel.py"
Mode = Literal["smoke", "train", "eval"]

# LeRobot's nightly GPU image (CUDA, EGL, ffmpeg, Python 3.12, uv), pinned by digest. The pinned
# LeRobot commit is still installed into its own venv, so the image only supplies system libraries.
HF_IMAGE = "huggingface/lerobot-gpu@sha256:cf77ae9d66e80a887e78ccc4291256b0ac835c03212b6f39c8b91c5e2b055d7c"
# Hardware and the hard kill time per mode; the timeouts are what bound the bill.
HF_FLAVOR = {
    "smoke": ("a100-large", "75m"),
    "train": ("a100-large", "2h"),
    "eval": ("l4x1", "90m"),
    "eval_long": ("l4x1", "3h"),
}  # LIBERO-plus: serial episodes; glass blur is a per-pixel Python loop
HF_PRICE_PER_HOUR = {"a100-large": 2.50, "l4x1": 0.80}
HF_PROBE = [[64, "bf16"], [32, "bf16"], [16, "bf16"]]  # A100: bf16 is safe, so probe batch size only
KAGGLE_PROBE = [[bs, p] for bs in (32, 16, 8) for p in ("fp16", "no")]


def _plan(
    cfg: RunConfig,
    mode: Mode,
    policy_path: str | None,
    n_action_steps: int | None,
    work_root: str,
    out_root: str,
    eval_batch_size: int,
    probe: list,
    rename_map: dict | None = None,
    env_type: str = "libero",
    task_ids: list[int] | None = None,
    n_episodes: int = 10,
    extras: tuple[str, ...] = (),
) -> dict:
    if mode == "eval" and not policy_path:
        raise ValueError("eval mode needs policy_path")
    if mode == "train" and cfg.steps <= 0:
        raise ValueError(f"{cfg.name}: steps is {cfg.steps}; set the budget from the smoke test first")
    h = config_hash(cfg)
    output_dir = f"{work_root}/outputs/{cfg.name}-{h}"
    train_argv = [f"--output_dir={output_dir}" if a.startswith("--output_dir=") else a for a in render_train_cmd(cfg)]
    return {
        "name": cfg.name,
        "mode": mode,
        "lerobot_commit": cfg.lerobot_commit,
        "work_root": work_root,
        "out_root": out_root,
        "output_dir": output_dir,
        "mirror_repo": f"{cfg.hub_repo}-ckpt-{h}",  # an edited config never resumes another's checkpoint
        "probe": probe,
        "env_type": env_type,
        "extras": list(extras),
        "train_argv": train_argv,
        # batch_size counts parallel envs of one task, so it can't exceed that task's episodes.
        "eval_argv": render_eval_cmd(
            policy_path or cfg.hub_repo,
            seed=0,
            n_episodes=n_episodes,
            n_action_steps=n_action_steps,
            batch_size=min(eval_batch_size, n_episodes),
            rename_map=rename_map,
            env_type=env_type,
            task_ids=task_ids,
        ),
    }


def _write_script(plan: dict, path: Path) -> Path:
    src = KERNEL_SRC.read_text()
    marker = "PLAN = {}  # __PLAN__"
    assert marker in src, "run_kernel.py lost its PLAN marker"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Plan holds only str/int/list, so its JSON is also a valid Python literal.
    path.write_text(src.replace(marker, "PLAN = " + json.dumps(plan)))
    return path


def build_kernel(
    cfg: RunConfig,
    mode: Mode,
    out_root: Path,
    kaggle_user: str,
    policy_path: str | None = None,
    n_action_steps: int | None = None,
) -> Path:
    # /kaggle/tmp has far more room than /kaggle/working (~20 GB) for checkpoints.
    plan = _plan(cfg, mode, policy_path, n_action_steps, "/kaggle/tmp", "/kaggle/working", 1, KAGGLE_PROBE)
    slug = f"smolvla-{cfg.name}-{mode}".replace("_", "-")
    kdir = out_root / slug
    _write_script(plan, kdir / "run_kernel.py")
    (kdir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{kaggle_user}/{slug}",
                "title": slug,
                "code_file": "run_kernel.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "machine_shape": "NvidiaTeslaT4",
                "enable_internet": True,
                "dataset_sources": [],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=2,
        )
    )
    return kdir


@dataclass(frozen=True)
class HfJob:
    script: Path
    flavor: str
    timeout: str
    name: str


def build_hf_job(
    cfg: RunConfig,
    mode: Mode,
    out_root: Path,
    stage: str,
    results_repo: str,
    policy_path: str | None = None,
    n_action_steps: int | None = None,
    rename_map: dict | None = None,
    env_type: str = "libero",
    task_ids: list[int] | None = None,
    n_episodes: int = 10,
    extras: tuple[str, ...] = (),
    long: bool = False,
) -> HfJob:
    """Write a self-contained uv script for `hf jobs uv run`; outputs land in `results_repo/<stage>/`."""
    plan = _plan(
        cfg,
        mode,
        policy_path,
        n_action_steps,
        "/tmp/work",
        "/tmp/work/out",
        10,
        HF_PROBE,
        rename_map,
        env_type,
        task_ids,
        n_episodes,
        extras,
    )
    plan |= {"stage": stage, "results_repo": results_repo}
    flavor, timeout = HF_FLAVOR["eval_long" if long else mode]
    name = f"smolvla-{stage}".replace("_", "-")
    return HfJob(_write_script(plan, out_root / f"{name}.py"), flavor, timeout, name)
