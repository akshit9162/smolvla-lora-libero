# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub"]
# ///
"""Kaggle kernel or HF Jobs uv script: install a pinned LeRobot, then train / evaluate / smoke-test one run.

Standalone on purpose (the platform runs this file alone). `scripts/launch.py` replaces the
PLAN line below with the run's JSON plan before pushing. Checkpoints are mirrored to a
private Hugging Face repo so a killed 12-hour session resumes instead of restarting.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

PLAN = {}  # __PLAN__

# Kaggle defaults; HF Jobs plans point both at /tmp/work (the container is discarded afterwards,
# so everything under OUT is uploaded to the results repo when the run ends).
WORK = Path(PLAN.get("work_root", "/kaggle/tmp"))
OUT = Path(PLAN.get("out_root", "/kaggle/working"))
LOG = OUT / "log.txt"
VENV = WORK / "venv"
# LeRobot's meter line: ... data_s:… prep_s:… updt_s:… step_s:<seconds per step> smp/s:… mem_gb:…
_STEP_S = re.compile(r"\bstep_s:([0-9.]+)")
_MEM_GB = re.compile(r"\bmem_gb:([0-9.]+)")


def steps_per_sec(log: str) -> float | None:
    """Mean training throughput from LeRobot's `step_s:` meter (data + prep + update time)."""
    times = [float(t) for t in _STEP_S.findall(log)]
    return len(times) / sum(times) if times else None


def peak_mem_gb(log: str) -> float | None:
    mems = [float(m) for m in _MEM_GB.findall(log)]
    return max(mems) if mems else None


def with_overrides(argv: list[str], overrides: dict[str, str]) -> list[str]:
    """Replace `--flag=value` entries in argv (appending flags that are absent)."""
    out = list(argv)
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


def step_identifier(step: int, total_steps: int) -> str:
    """Same naming as lerobot.common.train_utils.get_step_identifier."""
    return f"{step:0{max(6, len(str(total_steps)))}d}"


def install_checkpoint(src_last: Path, ckpt_dir: Path, total_steps: int) -> Path:
    """Turn a downloaded `checkpoints/last` into `<ckpt_dir>/<step>` plus a relative `last` symlink.

    LeRobot replaces `last` on its next save only if `last` is a symlink, so a plain
    directory there would crash training at the first checkpoint after a resume.
    Returns the train_config.json to resume from.
    """
    step = json.loads((src_last / "training_state" / "training_step.json").read_text())["step"]
    target = ckpt_dir / step_identifier(step, total_steps)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(src_last), str(target))
    last = ckpt_dir / "last"
    if last.is_symlink() or last.exists():
        last.unlink() if last.is_symlink() else shutil.rmtree(last)
    last.symlink_to(target.name)
    return last / "pretrained_model" / "train_config.json"


def prune_checkpoints(ckpt_dir: Path) -> None:
    """Delete every step directory except the one `last` points to (LeRobot keeps them all)."""
    last = ckpt_dir / "last"
    if not last.is_symlink():
        return
    keep = last.resolve()
    for p in ckpt_dir.iterdir():
        if p.is_dir() and not p.is_symlink() and p.resolve() != keep:
            shutil.rmtree(p)


def NOT_FOUND_ERRORS() -> tuple[type[Exception], ...]:  # noqa: N802  (lazy: hub lib loads after setup)
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    return (RepositoryNotFoundError, EntryNotFoundError)


def hf_token() -> str | None:
    """HF Jobs passes the token as a secret env var; Kaggle keeps it in its secrets store."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient  # only exists on Kaggle

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # noqa: BLE001
        log(f"HF_TOKEN secret not available ({e})")
        return None


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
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
    token = hf_token()
    if token:
        os.environ["HF_TOKEN"] = token
    if (PLAN["mode"] in ("train", "smoke") or PLAN.get("results_repo")) and not token:
        raise SystemExit("HF_TOKEN is required to mirror checkpoints and upload results; attach the secret")
    # LeRobot needs Python >= 3.12; Kaggle's image may be older, so use a uv-managed 3.12 venv.
    # --torch-backend=auto picks the torch CUDA build that matches the machine's driver.
    pkg = f"lerobot[smolvla,libero,peft] @ git+https://github.com/huggingface/lerobot@{PLAN['lerobot_commit']}"
    uv = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]
    if uv[0] == sys.executable:  # Kaggle: no uv, and huggingface_hub may be missing
        run([sys.executable, "-m", "pip", "install", "-q", "uv", "huggingface_hub"])
    run([*uv, "venv", str(VENV), "--python", "3.12"])
    run([*uv, "pip", "install", "--python", str(VENV / "bin" / "python"), "--torch-backend=auto", pkg])
    os.environ["PATH"] = f"{VENV / 'bin'}{os.pathsep}{os.environ['PATH']}"  # lerobot-train / lerobot-eval
    # Fail now, not after a silent CPU fallback that looks like a slow but successful probe.
    run([str(VENV / "bin" / "python"), "-c",
         "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('GPU', torch.cuda.get_device_name())"])
    # hf-libero asks where to keep datasets on its first import and dies on EOF in a headless job.
    # Answer "n" (package defaults) once here, which writes ~/.libero/config.yaml for every later import.
    subprocess.run([str(VENV / "bin" / "python"), "-c", "import libero.libero"], input="n\n", text=True, check=True)


# --- checkpoint mirroring ---------------------------------------------------------------

def _ckpt_dir() -> Path:
    return Path(PLAN["output_dir"]) / "checkpoints"


def _total_steps(argv: list[str]) -> int:
    return int(next(a for a in argv if a.startswith("--steps=")).split("=", 1)[1])


def pull_checkpoint(total_steps: int) -> Path | None:
    """Restore checkpoints/last from the hub mirror, if one exists. Returns its train_config.json."""
    from huggingface_hub import snapshot_download

    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        try:
            snapshot_download(PLAN["mirror_repo"], allow_patterns=["checkpoints/last/**"], local_dir=tmp)
        except NOT_FOUND_ERRORS() as e:  # absent on a first run; anything else must not mean "start over"
            log(f"no checkpoint mirror yet ({type(e).__name__})")
            return None
        src = Path(tmp) / "checkpoints" / "last"
        if not (src / "training_state" / "training_step.json").exists():
            return None
        return install_checkpoint(src, _ckpt_dir(), total_steps)


def push_checkpoint() -> None:
    last = _ckpt_dir() / "last"
    if not last.exists():
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(PLAN["mirror_repo"], private=True, exist_ok=True)
    api.upload_folder(folder_path=str(last.resolve()), path_in_repo="checkpoints/last", repo_id=PLAN["mirror_repo"])
    log(f"mirrored {last.resolve().name} to {PLAN['mirror_repo']}")
    prune_checkpoints(_ckpt_dir())


def mirror_while(proc_done: threading.Event, every_s: int = 900) -> None:
    pushed = None
    while not proc_done.wait(every_s):
        last = _ckpt_dir() / "last"
        if last.exists() and last.resolve() != pushed:
            pushed = last.resolve()
            push_checkpoint()


def delete_mirror() -> None:
    from huggingface_hub import HfApi

    HfApi().delete_repo(PLAN["mirror_repo"], missing_ok=True)


# --- modes ------------------------------------------------------------------------------

def train(argv: list[str]) -> str:
    cfg = pull_checkpoint(_total_steps(argv))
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
    delete_mirror()  # a stale mirror from an earlier smoke run would make this one train 0 steps
    base = with_overrides(PLAN["train_argv"], {"--log_freq": "10"})
    probe_root = f"{WORK}/probe"
    chosen = None
    for bs, precision in PLAN["probe"]:
        argv = with_overrides(base, {"--steps": "30", "--batch_size": str(bs), "--save_freq": "1000000",
                                     "--policy.push_to_hub": "false", "--output_dir": f"{probe_root}-{bs}-{precision}",
                                     "--accelerator.mixed_precision": precision})
        code, out = run(argv, check=False)
        shutil.rmtree(f"{probe_root}-{bs}-{precision}", ignore_errors=True)
        if code == 0:
            chosen = {"batch_size": bs, "mixed_precision": precision,
                      "steps_per_sec": steps_per_sec(out), "peak_mem_gb": peak_mem_gb(out)}
            break
        log(f"probe failed: batch {bs}, mixed_precision {precision}")
    log("PROBE " + json.dumps(chosen))
    if not chosen:
        raise SystemExit("no batch size / precision combination trained")

    argv = with_overrides(base, {"--batch_size": str(chosen["batch_size"]),
                                 "--accelerator.mixed_precision": chosen["mixed_precision"]})
    out = train(with_overrides(argv, {"--steps": "100"}))
    log(f"THROUGHPUT steps_per_sec={steps_per_sec(out)} peak_mem_gb={peak_mem_gb(out)}")
    # Resume check in the hard case: a fresh session has only the hub mirror, not the local symlinks.
    shutil.rmtree(PLAN["output_dir"], ignore_errors=True)
    train(with_overrides(argv, {"--steps": "200"}))
    eval_argv = with_overrides(PLAN["eval_argv"], {"--policy.path": f"{PLAN['output_dir']}/checkpoints/last/pretrained_model",
                                                    "--eval.n_episodes": "1"})
    run(eval_argv + [f"--output_dir={OUT}/eval_smoke"])
    log("SMOKE OK")


def publish_outputs() -> None:
    """Upload log + eval outputs to `<results_repo>/<stage>/` (HF Jobs containers are discarded)."""
    if not PLAN.get("results_repo") or not os.environ.get("HF_TOKEN"):
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(PLAN["results_repo"], repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(OUT), path_in_repo=PLAN["stage"], repo_id=PLAN["results_repo"],
                      repo_type="dataset", ignore_patterns=["**/videos/**", "*.mp4"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        setup()
        mode = PLAN["mode"]
        if mode == "smoke":
            smoke()
        elif mode == "train":
            train(PLAN["train_argv"])
        elif mode == "eval":
            run(PLAN["eval_argv"] + [f"--output_dir={OUT}/eval_{PLAN['name']}"])
        else:
            raise SystemExit(f"unknown mode {mode}")
        log(f"STAGE OK {PLAN.get('stage', mode)}")
    finally:
        publish_outputs()  # failures too: the log is how a failed stage gets diagnosed


if __name__ == "__main__" and PLAN:
    main()
