"""Build a Kaggle kernel directory for one run (and optionally push it)."""

import json
from pathlib import Path
from typing import Literal

from vlaexp.config import RunConfig, config_hash, render_eval_cmd, render_train_cmd

KERNEL_SRC = Path(__file__).resolve().parents[2] / "kaggle" / "run_kernel.py"
Mode = Literal["smoke", "train", "eval"]


def build_kernel(cfg: RunConfig, mode: Mode, out_root: Path, kaggle_user: str, policy_path: str | None = None,
                 n_action_steps: int | None = None) -> Path:
    if mode == "eval" and not policy_path:
        raise ValueError("eval mode needs policy_path")
    if mode == "train" and cfg.steps <= 0:
        raise ValueError(f"{cfg.name}: steps is {cfg.steps}; set the budget from the smoke test first")
    h = config_hash(cfg)
    # /kaggle/tmp has far more room than /kaggle/working (~20 GB) for checkpoints.
    output_dir = f"/kaggle/tmp/outputs/{cfg.name}-{h}"
    train_argv = [f"--output_dir={output_dir}" if a.startswith("--output_dir=") else a for a in render_train_cmd(cfg)]
    plan = {
        "name": cfg.name,
        "mode": mode,
        "lerobot_commit": cfg.lerobot_commit,
        "output_dir": output_dir,
        "mirror_repo": f"{cfg.hub_repo}-ckpt-{h}",  # an edited config never resumes another's checkpoint
        "train_argv": train_argv,
        "eval_argv": render_eval_cmd(policy_path or cfg.hub_repo, seed=0, n_action_steps=n_action_steps),
    }
    slug = f"smolvla-{cfg.name}-{mode}".replace("_", "-")
    kdir = out_root / slug
    kdir.mkdir(parents=True, exist_ok=True)
    src = KERNEL_SRC.read_text()
    marker = "PLAN = {}  # __PLAN__"
    assert marker in src, "run_kernel.py lost its PLAN marker"
    # Plan holds only str/int/list, so its JSON is also a valid Python literal.
    (kdir / "run_kernel.py").write_text(src.replace(marker, "PLAN = " + json.dumps(plan)))
    (kdir / "kernel-metadata.json").write_text(json.dumps({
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
    }, indent=2))
    return kdir
