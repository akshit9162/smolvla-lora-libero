import importlib.util
import json
from pathlib import Path

from vlaexp.config import RunConfig, render_train_cmd
from vlaexp.launch import build_hf_job

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_kernel", ROOT / "kaggle" / "run_kernel.py")
run_kernel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_kernel)

CFG = RunConfig(
    name="a_default",
    group="abc",
    lerobot_commit="abc123",
    seed=1000,
    steps=13500,
    batch_size=64,
    lr=1e-4,
    scheduler_decay_lr=2.5e-6,
    precision="bf16",
    hub_repo="user/smolvla-a-default",
    save_freq=2000,
)


def _plan(job) -> dict:
    line = next(ln for ln in job.script.read_text().splitlines() if ln.startswith("PLAN = "))
    return json.loads(line.removeprefix("PLAN = "))


def test_train_job_on_a100_with_tmp_paths(tmp_path: Path):
    job = build_hf_job(CFG, "train", tmp_path, stage="train_a", results_repo="user/res")
    assert (job.flavor, job.timeout) == ("a100-large", "2h")
    plan = _plan(job)
    assert plan["output_dir"].startswith("/tmp/work/outputs/a_default-")
    assert plan["out_root"] == "/tmp/work/out" and plan["stage"] == "train_a"
    assert plan["results_repo"] == "user/res"
    assert "huggingface_hub" in job.script.read_text().split("PLAN = ")[0]  # PEP 723 deps for `uv run`


def test_eval_job_on_l4_with_batched_envs(tmp_path: Path):
    job = build_hf_job(
        CFG,
        "eval",
        tmp_path,
        stage="eval_a",
        results_repo="user/res",
        policy_path="user/smolvla-a-default",
        n_action_steps=1,
    )
    assert job.flavor == "l4x1"
    argv = _plan(job)["eval_argv"]
    assert "--eval.batch_size=10" in argv and "--policy.n_action_steps=1" in argv


def test_smoke_probes_large_bf16_batches_first(tmp_path: Path):
    job = build_hf_job(CFG, "smoke", tmp_path, stage="smoke", results_repo="user/res")
    assert _plan(job)["probe"][0] == [64, "bf16"]


def test_bf16_reaches_accelerator():
    assert "--accelerator.mixed_precision=bf16" in render_train_cmd(CFG)


def test_token_prefers_environment(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "from-env")
    assert run_kernel.hf_token() == "from-env"


def test_parity_eval_maps_libero_cameras(tmp_path: Path):
    from vlaexp.pipeline import LIBERO_TO_SMOLVLA, STAGES

    parity = next(s for s in STAGES if s.name == "parity")
    job = build_hf_job(
        CFG,
        "eval",
        tmp_path,
        stage="parity",
        results_repo="user/res",
        policy_path=parity.policy,
        n_action_steps=1,
        rename_map=parity.rename_map,
    )
    flag = next(a for a in _plan(job)["eval_argv"] if a.startswith("--rename_map="))
    assert (
        json.loads(flag.split("=", 1)[1])
        == LIBERO_TO_SMOLVLA
        == {
            "observation.images.image": "observation.images.camera1",
            "observation.images.image2": "observation.images.camera2",
        }
    )


def _stage(name):
    from vlaexp.pipeline import STAGES

    return next(s for s in STAGES if s.name == name)


def test_plus_job_runs_sampled_variants_serially_with_more_time(tmp_path: Path):
    from vlaexp.pipeline import plus_task_ids

    st = _stage("plus_a")
    job = build_hf_job(
        CFG,
        "eval",
        tmp_path,
        stage=st.name,
        results_repo="user/res",
        policy_path="user/a",
        n_action_steps=st.n_action_steps,
        env_type=st.env_type,
        task_ids=plus_task_ids(),
        n_episodes=st.n_episodes,
        long=True,
    )
    plan = _plan(job)
    assert (job.flavor, job.timeout) == ("l4x1", "3h") and plan["env_type"] == "libero_plus"
    argv = plan["eval_argv"]
    assert "--env.type=libero_plus" in argv and "--eval.batch_size=1" in argv and "--eval.n_episodes=1" in argv
    ids = next(a for a in argv if a.startswith("--env.task_ids="))
    assert len(ids.split(",")) == 210


def test_pi05_job_installs_pi_extra_and_replans_every_10(tmp_path: Path):
    st = _stage("pi05")
    job = build_hf_job(
        CFG,
        "eval",
        tmp_path,
        stage=st.name,
        results_repo="user/res",
        policy_path=st.policy,
        n_action_steps=st.n_action_steps,
        extras=st.extras,
    )
    plan = _plan(job)
    assert plan["extras"] == ["pi"] and st.policy == "lerobot/pi05_libero_finetuned_v044"
    assert "--policy.n_action_steps=10" in plan["eval_argv"]
    assert not any(a.startswith("--rename_map") for a in plan["eval_argv"])  # pi05 reads image/image2 as-is


def test_kernel_installs_requested_extras():
    assert run_kernel.lerobot_spec("abc", ["pi"]) == (
        "lerobot[smolvla,libero,peft,pi] @ git+https://github.com/huggingface/lerobot@abc"
    )


def test_plus_assets_dir_is_the_shallowest_match(tmp_path: Path):
    (tmp_path / "LIBERO-plus" / "assets" / "scenes" / "assets").mkdir(parents=True)
    assert run_kernel.shallowest_dir(tmp_path, "assets") == tmp_path / "LIBERO-plus" / "assets"


def test_libero_config_points_at_the_fork(tmp_path: Path):
    pkg = tmp_path / "libero-plus" / "libero" / "libero"
    cfg = run_kernel.libero_config(pkg)
    assert f"assets: {pkg}/assets" in cfg and f"init_states: {pkg}/init_files" in cfg
    assert f"datasets: {pkg.parent}/datasets" in cfg


def test_wand_preload_hook_runs_only_with_magick_home(tmp_path: Path):
    line = run_kernel.WAND_PRELOAD_PTH
    assert line.startswith("import ") and "\n" not in line.strip()  # .pth: one executable line
    assert "MAGICK_HOME" in line and "wand.api" in line


def test_numpy2_patch_rewrites_removed_aliases(tmp_path: Path):
    f = tmp_path / "libero" / "envs" / "env_wrapper.py"
    f.parent.mkdir(parents=True)
    f.write_text("a = np.empty((2, 2), dtype=np.float_)\nb = np.NaN + np.Inf\nc = np.float64(1)\nd = np.complex_\n")
    n = run_kernel.patch_numpy2(tmp_path)
    assert f.read_text() == (
        "a = np.empty((2, 2), dtype=np.float64)\nb = np.nan + np.inf\nc = np.float64(1)\nd = np.complex128\n"
    )
    assert n == 4


def test_fork_patch_sizes_fog_to_the_image_and_fails_loudly_on_drift(tmp_path: Path):
    import pytest

    f = tmp_path / "libero" / "libero" / "envs" / "env_wrapper.py"
    f.parent.mkdir(parents=True)
    f.write_text(
        "    x += c[0] * plasma_fractal(wibbledecay=c[1])[:height_x, :weight_x][..., np.newaxis]\n"
        "    x = cv2.imdecode(np.fromstring(x.make_blob(), np.uint8),\n"
    )
    run_kernel.patch_libero_plus_fork(tmp_path)
    src = f.read_text()
    assert "plasma_fractal(mapsize=max(256, 1 << (max(height_x, weight_x) - 1).bit_length()), wibbledecay=c[1])" in src
    assert "np.frombuffer(x.make_blob(), np.uint8)" in src
    with pytest.raises(SystemExit, match="fork changed"):
        run_kernel.patch_libero_plus_fork(tmp_path)  # already patched: the expected text is gone


def test_fog_map_size_rule():
    size = lambda h, w: max(256, 1 << (max(h, w) - 1).bit_length())  # noqa: E731
    assert size(256, 256) == 256 and size(360, 360) == 512 and size(128, 128) == 256


def test_download_retries_transient_http_errors(monkeypatch, tmp_path: Path):
    import io
    import urllib.error

    calls = []

    def fake_urlopen(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)
        return io.BytesIO(b"ok")

    monkeypatch.setattr(run_kernel.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(run_kernel, "LOG", tmp_path / "log.txt")
    assert run_kernel.download("https://x", tries=5, wait_s=0) == b"ok" and len(calls) == 3
