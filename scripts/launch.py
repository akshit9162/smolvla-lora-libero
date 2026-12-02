"""Build a Kaggle kernel for a run and push it: uv run python scripts/launch.py --config configs/X.toml --mode train"""

import argparse
import json
import subprocess
from pathlib import Path

from vlaexp.config import load_config
from vlaexp.launch import build_kernel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--mode", required=True, choices=["smoke", "train", "eval"])
    ap.add_argument("--policy-path", help="hub id or path to evaluate (eval mode)")
    ap.add_argument("--n-action-steps", type=int)
    ap.add_argument("--dry-run", action="store_true", help="build the kernel dir but do not push")
    args = ap.parse_args()

    creds = Path.home() / ".kaggle" / "kaggle.json"
    if not creds.exists():
        raise SystemExit("~/.kaggle/kaggle.json missing: download an API token from kaggle.com > Settings")
    user = json.loads(creds.read_text())["username"]
    kdir = build_kernel(load_config(args.config), args.mode, Path("build"), user, args.policy_path, args.n_action_steps)
    print(f"kernel built at {kdir}")
    if not args.dry_run:
        subprocess.run(["uvx", "kaggle", "kernels", "push", "-p", str(kdir)], check=True)
        print(f"pushed; follow with: uvx kaggle kernels status {user}/{kdir.name}")


if __name__ == "__main__":
    main()
