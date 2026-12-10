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
import urllib.request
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


def NOT_FOUND_ERRORS() -> tuple[type[Exception], ...]:
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    return (RepositoryNotFoundError, EntryNotFoundError)


def hf_token() -> str | None:
    """HF Jobs passes the token as a secret env var; Kaggle keeps it in its secrets store."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient  # only exists on Kaggle

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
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


def lerobot_spec(commit: str, extras: list[str]) -> str:
    return f"lerobot[{','.join(['smolvla', 'libero', 'peft', *extras])}] @ git+https://github.com/huggingface/lerobot@{commit}"


def setup() -> None:
    os.environ["MUJOCO_GL"] = "egl"
    token = hf_token()
    if token:
        os.environ["HF_TOKEN"] = token
    if (PLAN["mode"] in ("train", "smoke") or PLAN.get("results_repo")) and not token:
        raise SystemExit("HF_TOKEN is required to mirror checkpoints and upload results; attach the secret")
    # LeRobot needs Python >= 3.12; Kaggle's image may be older, so use a uv-managed 3.12 venv.
    # --torch-backend=auto picks the torch CUDA build that matches the machine's driver.
    pkg = lerobot_spec(PLAN["lerobot_commit"], PLAN.get("extras", []))
    uv = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]
    if uv[0] == sys.executable:  # Kaggle: no uv, and huggingface_hub may be missing
        run([sys.executable, "-m", "pip", "install", "-q", "uv", "huggingface_hub"])
    run([*uv, "venv", str(VENV), "--python", "3.12"])
    run([*uv, "pip", "install", "--python", str(VENV / "bin" / "python"), "--torch-backend=auto", pkg])
    os.environ["PATH"] = f"{VENV / 'bin'}{os.pathsep}{os.environ['PATH']}"  # lerobot-train / lerobot-eval
    # Fail now, not after a silent CPU fallback that looks like a slow but successful probe.
    run(
        [
            str(VENV / "bin" / "python"),
            "-c",
            "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; "
            "print('GPU', torch.cuda.get_device_name())",
        ]
    )
    if PLAN.get("env_type") == "libero_plus":
        setup_libero_plus(uv, str(VENV / "bin" / "python"))
        return
    # hf-libero asks where to keep datasets on its first import and dies on EOF in a headless job.
    # Answer "n" (package defaults) once here, which writes ~/.libero/config.yaml for every later import.
    subprocess.run([str(VENV / "bin" / "python"), "-c", "import libero.libero"], input="n\n", text=True, check=True)


# Pins from LeRobot's docker/Dockerfile.sim (libero_plus_native stage) at the pinned commit.
LIBERO_PLUS_REPO = "https://github.com/sylvestf/LIBERO-plus.git"
LIBERO_PLUS_SHA = "4976dc30028e805ff8094b55501d532c48fec182"
LIBERO_PLUS_ASSETS_REV = "dd2bd61b7d9a6fef1abc52d606e983b41886a149"
LIBERO_PLUS_DEPS = [
    "robosuite==1.4.1",
    "bddl==1.0.1",
    "easydict==1.13",
    "mujoco==3.7.0",
    "matplotlib==3.10.8",
    "Wand==0.6.13",
    "scikit-image==0.25.2",
    "gym==0.26.2",
    "future",
]
MICROMAMBA_URL = "https://micro.mamba.pm/api/micromamba/linux-64/latest"
# Loaded by every Python start in the venv: ImageMagick (and its OpenMP runtime) must be mapped before
# torch/OpenCV/OpenGL fill the process, or dlopen can fail later and Wand reports "library not found".
WAND_PRELOAD_PTH = "import os; os.environ.get('MAGICK_HOME') and __import__('wand.api')\n"
# The eval's own import chain, then the real dlopen error if Wand still cannot load.
PLUS_IMPORT_CHECK = """
import ctypes, glob, os, sys
import torch, cv2, robosuite
try:
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero import benchmark
except ImportError as e:
    for lib in sorted(glob.glob(os.environ['MAGICK_HOME'] + '/lib/libMagickWand*.so*')):
        try:
            ctypes.CDLL(lib)
        except OSError as err:
            print('dlopen', lib, '->', err)
    raise
n = benchmark.get_benchmark_dict()['libero_spatial']().n_tasks
print('LIBERO-plus spatial variants', n)
assert n == 2402, n
"""


def download(url: str, tries: int = 6, wait_s: int = 30) -> bytes:
    """GET with retries: package mirrors return 5xx often enough to kill a job at setup."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return r.read()
        except Exception as e:
            if attempt == tries - 1:
                raise
            log(f"download failed ({e}); retry {attempt + 1}/{tries - 1} in {wait_s}s")
            time.sleep(wait_s)
    raise AssertionError("unreachable")


def shallowest_dir(root: Path, name: str) -> Path:
    found = sorted((p for p in root.rglob(name) if p.is_dir()), key=lambda p: len(p.parts))
    if not found:
        raise SystemExit(f"no '{name}' directory under {root}")
    return found[0]


# Aliases NumPy 2 removed; the LIBERO-plus fork still uses some (np.float_ in the fog perturbation).
_NUMPY2 = {
    r"np\.float_\b": "np.float64",
    r"np\.complex_\b": "np.complex128",
    r"np\.NaN\b": "np.nan",
    r"np\.Inf\b": "np.inf",
    r"np\.bool8\b": "np.bool_",
}


def patch_numpy2(root: Path) -> int:
    """Rewrite removed NumPy aliases in every .py file under root; returns the number of replacements."""
    total = 0
    for f in root.rglob("*.py"):
        src = out = f.read_text()
        for pattern, new in _NUMPY2.items():
            out, n = re.subn(pattern, new, out)
            total += n
        if out != src:
            f.write_text(out)
    return total


# Exact-text fixes to the fork's sensor-noise code, which assumes 256-pixel images and NumPy 1.
_FORK_FIXES = {
    # The fog noise map is a fixed 256x256; size it to the image (same map at 256, cropped 512 at 360).
    "plasma_fractal(wibbledecay=c[1])[:height_x, :weight_x]": (
        "plasma_fractal(mapsize=max(256, 1 << (max(height_x, weight_x) - 1).bit_length()), wibbledecay=c[1])"
        "[:height_x, :weight_x]"
    ),
    "np.fromstring(x.make_blob(), np.uint8)": "np.frombuffer(x.make_blob(), np.uint8)",
}


def patch_libero_plus_fork(root: Path) -> None:
    f = root / "libero" / "libero" / "envs" / "env_wrapper.py"
    src = f.read_text()
    for old, new in _FORK_FIXES.items():
        if src.count(old) != 1:
            raise SystemExit(f"LIBERO-plus fork changed: expected one '{old}' in {f}")
        src = src.replace(old, new)
    f.write_text(src)


def libero_config(pkg: Path) -> str:
    """~/.libero/config.yaml pointing LIBERO-plus at its own assets, BDDL files and init states."""
    return (
        f"assets: {pkg}/assets\nbddl_files: {pkg}/bddl_files\n"
        f"datasets: {pkg.parent}/datasets\ninit_states: {pkg}/init_files\n"
    )


def setup_libero_plus(uv: list[str], py: str) -> None:
    import io
    import tarfile
    import zipfile

    # Wand (the sensor-noise perturbations) needs ImageMagick's shared library, and the image runs as a
    # non-root user without apt. conda-forge into a user prefix instead; libstdcxx<15 keeps its C++ ABI
    # within what Ubuntu 24.04's libstdc++ (already loaded by torch) provides.
    mamba = WORK / "mamba"
    mamba.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(download(MICROMAMBA_URL)), mode="r|bz2") as tar:
        for member in tar:
            if member.name == "bin/micromamba":
                (mamba / "micromamba").write_bytes(tar.extractfile(member).read())
                break
    (mamba / "micromamba").chmod(0o755)
    magick = WORK / "magick"
    run(
        [
            str(mamba / "micromamba"),
            "create",
            "-y",
            "-q",
            "-r",
            str(mamba / "root"),
            "-p",
            str(magick),
            "-c",
            "conda-forge",
            "imagemagick",
            "libstdcxx<15",
        ]
    )
    os.environ["MAGICK_HOME"] = str(magick)
    site = subprocess.run(
        [py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    Path(site, "zz_wand_preload.pth").write_text(WAND_PRELOAD_PTH)

    run([*uv, "pip", "install", "--python", py, *LIBERO_PLUS_DEPS])
    root = WORK / "libero-plus"
    run(["git", "clone", "-q", LIBERO_PLUS_REPO, str(root)])
    run(["git", "-C", str(root), "checkout", "-q", LIBERO_PLUS_SHA])
    log(f"patched {patch_numpy2(root / 'libero')} NumPy-1-only aliases in the LIBERO-plus fork")
    patch_libero_plus_fork(root)
    run([*uv, "pip", "install", "--python", py, "--no-deps", "-e", str(root)])
    run([*uv, "pip", "uninstall", "--python", py, "hf-libero"], check=False)  # `import libero` -> the fork
    os.environ["PYTHONPATH"] = str(root)  # the fork is a namespace package; the editable install alone misses it

    from huggingface_hub import hf_hub_download

    dl = WORK / "plus-dl"
    zip_path = hf_hub_download(
        "Sylvest/LIBERO-plus", "assets.zip", repo_type="dataset", revision=LIBERO_PLUS_ASSETS_REV, local_dir=str(dl)
    )
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dl / "x")
    Path(zip_path).unlink()
    pkg = root / "libero" / "libero"
    shutil.move(str(shallowest_dir(dl / "x", "assets")), str(pkg / "assets"))  # scene XMLs resolve inside the package
    shutil.rmtree(dl, ignore_errors=True)
    cfg = Path.home() / ".libero" / "config.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(libero_config(pkg))
    run([py, "-c", PLUS_IMPORT_CHECK])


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
        argv = with_overrides(
            base,
            {
                "--steps": "30",
                "--batch_size": str(bs),
                "--save_freq": "1000000",
                "--policy.push_to_hub": "false",
                "--output_dir": f"{probe_root}-{bs}-{precision}",
                "--accelerator.mixed_precision": precision,
            },
        )
        code, out = run(argv, check=False)
        shutil.rmtree(f"{probe_root}-{bs}-{precision}", ignore_errors=True)
        if code == 0:
            chosen = {
                "batch_size": bs,
                "mixed_precision": precision,
                "steps_per_sec": steps_per_sec(out),
                "peak_mem_gb": peak_mem_gb(out),
            }
            break
        log(f"probe failed: batch {bs}, mixed_precision {precision}")
    log("PROBE " + json.dumps(chosen))
    if not chosen:
        raise SystemExit("no batch size / precision combination trained")

    argv = with_overrides(
        base, {"--batch_size": str(chosen["batch_size"]), "--accelerator.mixed_precision": chosen["mixed_precision"]}
    )
    out = train(with_overrides(argv, {"--steps": "100"}))
    log(f"THROUGHPUT steps_per_sec={steps_per_sec(out)} peak_mem_gb={peak_mem_gb(out)}")
    # Resume check in the hard case: a fresh session has only the hub mirror, not the local symlinks.
    shutil.rmtree(PLAN["output_dir"], ignore_errors=True)
    train(with_overrides(argv, {"--steps": "200"}))
    eval_argv = with_overrides(
        PLAN["eval_argv"],
        {"--policy.path": f"{PLAN['output_dir']}/checkpoints/last/pretrained_model", "--eval.n_episodes": "1"},
    )
    run([*eval_argv, f"--output_dir={OUT}/eval_smoke"])
    log("SMOKE OK")


def publish_outputs() -> None:
    """Upload log + eval outputs to `<results_repo>/<stage>/` (HF Jobs containers are discarded)."""
    if not PLAN.get("results_repo") or not os.environ.get("HF_TOKEN"):
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(PLAN["results_repo"], repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(OUT),
        path_in_repo=PLAN["stage"],
        repo_id=PLAN["results_repo"],
        repo_type="dataset",
        ignore_patterns=["**/videos/**", "*.mp4"],
    )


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
