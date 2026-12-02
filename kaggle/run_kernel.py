"""Kaggle kernel: install a pinned LeRobot, then train / evaluate / smoke-test one run.

Standalone on purpose (Kaggle runs this file alone). `scripts/launch.py` replaces the
PLAN line below with the run's JSON plan before pushing. Checkpoints are mirrored to a
private Hugging Face repo so a killed 12-hour session resumes instead of restarting.
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

PLAN = {}  # __PLAN__

LOG = Path("/kaggle/working/log.txt")
VENV = Path("/kaggle/tmp/venv")
_STEP_LINE = re.compile(r"step:\S+.*?updt_s:([0-9.]+)\s+data_s:([0-9.]+)")


def steps_per_sec(log: str) -> float | None:
    """Mean training throughput from LeRobot's periodic `step:... updt_s:... data_s:...` lines."""
    times = [float(u) + float(d) for u, d in _STEP_LINE.findall(log)]
    return len(times) / sum(times) if times else None


def with_overrides(argv: list[str], overrides: dict[str, str]) -> list[str]:
    """Replace `--flag=value` entries in argv (appending flags that are absent)."""
    out = [a for a in argv]
    for flag, value in overrides.items():
        idx = [i for i, a in enumerate(out) if a.split("=", 1)[0] == flag]
        if idx:
            out[idx[0]] = f"{flag}={value}"
        else:
            out.append(f"{flag}={value}")
    return out


def resume_argv(argv: list[str], train_config: Path) -> list[str]:
    """Resume from a checkpoint's saved config, keeping this launch's step target."""
    steps = [a for a in argv if a.startswith("--steps=")]
    return ["lerobot-train", f"--config_path={train_config}", "--resume=true", *steps]


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def run(argv: list[str], check: bool = True) -> tuple[int, str]:
    log("$ " + " ".join(argv))
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    chunks = []
    for line in proc.stdout:
        chunks.append(line)
        sys.stdout.write(line)
        with LOG.open("a") as f:
            f.write(line)
    code = proc.wait()
    if check and code:
        raise SystemExit(f"command failed with exit code {code}")
    return code, "".join(chunks)


def setup() -> None:
    os.environ["MUJOCO_GL"] = "egl"
    try:
        from kaggle_secrets import UserSecretsClient  # only exists on Kaggle

        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # noqa: BLE001
        log(f"HF_TOKEN secret not available ({e}); hub mirroring disabled")
    # LeRobot needs Python >= 3.12; Kaggle's image may be older, so use a uv-managed 3.12 venv.
    pkg = f"lerobot[smolvla,libero,peft] @ git+https://github.com/huggingface/lerobot@{PLAN['lerobot_commit']}"
    run([sys.executable, "-m", "pip", "install", "-q", "uv", "huggingface_hub"])
    run([sys.executable, "-m", "uv", "venv", str(VENV), "--python", "3.12"])
    run([sys.executable, "-m", "uv", "pip", "install", "--python", str(VENV / "bin" / "python"), pkg])
    os.environ["PATH"] = f"{VENV / 'bin'}{os.pathsep}{os.environ['PATH']}"  # lerobot-train / lerobot-eval


# --- checkpoint mirroring ---------------------------------------------------------------

def _ckpt_dir() -> Path:
    return Path(PLAN["output_dir"]) / "checkpoints"


def pull_checkpoint() -> Path | None:
    """Download checkpoints/last from the hub mirror, if any. Returns its train_config.json."""
    if not os.environ.get("HF_TOKEN"):
        return None
    from huggingface_hub import snapshot_download

    try:
        local = snapshot_download(PLAN["mirror_repo"], allow_patterns=["checkpoints/last/**"], local_dir=PLAN["output_dir"])
    except Exception as e:  # noqa: BLE001  (repo absent on first run)
        log(f"no checkpoint mirror yet ({type(e).__name__})")
        return None
    cfg = Path(local) / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    return cfg if cfg.exists() else None


def push_checkpoint() -> None:
    last = _ckpt_dir() / "last"
    if not (last.exists() and os.environ.get("HF_TOKEN")):
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(PLAN["mirror_repo"], private=True, exist_ok=True)
    api.upload_folder(folder_path=str(last.resolve()), path_in_repo="checkpoints/last", repo_id=PLAN["mirror_repo"])
    log(f"mirrored {last.resolve().name} to {PLAN['mirror_repo']}")


def mirror_while(proc_done: threading.Event, every_s: int = 900) -> None:
    pushed = None
    while not proc_done.wait(every_s):
        last = _ckpt_dir() / "last"
        if last.exists() and last.resolve() != pushed:
            push_checkpoint()
            pushed = last.resolve()


# --- modes ------------------------------------------------------------------------------

def train(argv: list[str]) -> str:
    cfg = pull_checkpoint()
    if cfg is not None:
        log(f"resuming from {cfg}")
        argv = resume_argv(argv, cfg)
    done = threading.Event()
    threading.Thread(target=mirror_while, args=(done,), daemon=True).start()
    try:
        _, out = run(argv)
    finally:
        done.set()
        push_checkpoint()
    return out


def smoke() -> None:
    base = PLAN["train_argv"]
    probe_dir = "/kaggle/tmp/probe"
    chosen = None
    for bs in (32, 16, 8):
        for amp in ("true", "false"):
            argv = with_overrides(base, {"--steps": "20", "--batch_size": str(bs), "--save_freq": "1000000",
                                         "--policy.push_to_hub": "false", "--output_dir": f"{probe_dir}-{bs}-{amp}",
                                         "--policy.use_amp": amp})
            code, out = run(argv, check=False)
            if code == 0:
                chosen = {"batch_size": bs, "use_amp": amp == "true", "steps_per_sec": steps_per_sec(out)}
                break
            log(f"probe failed: batch {bs}, amp {amp}")
        if chosen:
            break
    log("PROBE " + json.dumps(chosen))
    if not chosen:
        raise SystemExit("no batch size / precision combination trained")

    argv = with_overrides(base, {"--batch_size": str(chosen["batch_size"]), "--policy.use_amp": str(chosen["use_amp"]).lower()})
    out = train(with_overrides(argv, {"--steps": "100"}))
    log(f"THROUGHPUT steps_per_sec={steps_per_sec(out)}")
    # Resume check: a second train() call must pick the mirrored step-100 checkpoint up.
    train(with_overrides(argv, {"--steps": "200"}))
    eval_argv = with_overrides(PLAN["eval_argv"], {"--policy.path": f"{PLAN['output_dir']}/checkpoints/last/pretrained_model",
                                                    "--eval.n_episodes": "1"})
    run(eval_argv + ["--output_dir=/kaggle/working/eval_smoke"])
    log("SMOKE OK")


def main() -> None:
    setup()
    mode = PLAN["mode"]
    if mode == "smoke":
        smoke()
    elif mode == "train":
        train(PLAN["train_argv"])
    elif mode == "eval":
        run(PLAN["eval_argv"] + [f"--output_dir=/kaggle/working/eval_{PLAN['name']}"])
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__" and PLAN:
    main()
