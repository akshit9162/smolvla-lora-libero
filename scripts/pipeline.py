"""Run every stage on Hugging Face Jobs in order: uv run python scripts/pipeline.py [--until STAGE]

State lives in results/pipeline_state.json, so a re-run waits on the job already launched for a
stage instead of launching (and paying for) it again. Any failed stage stops the pipeline: no
automatic retries, so the bill stays under the worst case printed at start.
"""

import argparse
import json
import time
import uuid
from pathlib import Path

from huggingface_hub import HfApi, get_token, snapshot_download

from vlaexp.config import check_group, load_config
from vlaexp.launch import HF_IMAGE, build_hf_job
from vlaexp.pipeline import (STAGES, apply_budget, image_pull_failed, parse_smoke_log, pick_best, plus_task_ids,
                             step_budget, worst_case_cost)
from vlaexp.results import parse_eval_info

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
STATE = ROOT / "results" / "pipeline_state.json"
DOWNLOADS = ROOT / "results" / "hf"
NAMESPACE = "akshitgupta9162"
RESULTS_REPO = f"{NAMESPACE}/smolvla-lora-libero-results"
ABC = ("a_default", "b_lora_r64", "c_lora_r8")
FINAL = {"COMPLETED", "ERROR", "CANCELED", "DELETED"}


def say(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2))


def wait(api: HfApi, job_id: str) -> tuple[str, str]:
    """Block until the job ends; returns (stage, status message)."""
    last = None
    while True:
        try:
            status = api.inspect_job(job_id=job_id, namespace=NAMESPACE).status
        except Exception as e:  # noqa: BLE001  (this network resets TLS to huggingface.co; the job runs on)
            say(f"  status check failed ({type(e).__name__}); retrying in 60 s")
            time.sleep(60)
            continue
        stage = getattr(status.stage, "value", status.stage)  # JobStage enum -> plain str for the state file
        if stage != last:
            say(f"  job {job_id}: {stage}")
            last = stage
        if stage in FINAL:
            return stage, status.message or ""
        time.sleep(60)


def fetch_outputs(api: HfApi, stage: str, job_id: str) -> Path:
    out = DOWNLOADS / stage
    out.mkdir(parents=True, exist_ok=True)
    # The job's own stdout survives even a timeout kill, when the in-job upload never ran.
    for attempt in range(5):
        try:
            (out / "job_log.txt").write_text("\n".join(api.fetch_job_logs(job_id=job_id, namespace=NAMESPACE)))
            break
        except Exception as e:  # noqa: BLE001
            say(f"  log fetch failed ({type(e).__name__}), attempt {attempt + 1}/5")
            time.sleep(30)
    for attempt in range(5):
        try:
            snapshot_download(RESULTS_REPO, repo_type="dataset", allow_patterns=[f"{stage}/**"], local_dir=DOWNLOADS)
            break
        except Exception as e:  # noqa: BLE001  (network reset, or no repo if the job died before uploading)
            say(f"  outputs download failed ({type(e).__name__}), attempt {attempt + 1}/5")
            time.sleep(30)
    return out


def success_rate(eval_info: Path) -> float:
    episodes = [s for runs in parse_eval_info(eval_info).values() for s in runs]
    return sum(episodes) / len(episodes)


def submit_once(api, script: str, wait_s: int = 60, attempts: int = 6, **kw):
    """run_uv_job that survives connection resets without ever submitting the same stage twice.

    Every attempt carries a unique label; after a failure the job list is checked for it, because the
    reset may have come after the job was created.
    """
    tag = uuid.uuid4().hex
    for attempt in range(attempts):
        try:
            return api.run_uv_job(script, labels={"launch": tag}, **kw)
        except Exception as e:  # noqa: BLE001
            say(f"  launch attempt {attempt + 1} failed ({type(e).__name__}); checking whether the job was created")
            time.sleep(wait_s)
            for _ in range(attempts):
                try:
                    found = list(api.list_jobs(labels={"launch": tag}, namespace=NAMESPACE))
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(wait_s)
            else:
                raise
            if found:
                return found[0]
    raise SystemExit("could not launch the job after repeated connection failures")


def launch(api: HfApi, token: str, st, state: dict) -> dict:
    cfg_name = st.config or pick_best({state[f"eval_{c[0]}"]["config"]: state[f"eval_{c[0]}"]["success"] for c in ABC})
    cfg = load_config(CONFIGS / f"{cfg_name}.toml")
    if st.mode == "train":
        check_group([load_config(CONFIGS / f"{c}.toml") for c in ABC])
    policy = st.policy or (cfg.hub_repo if st.mode == "eval" else None)
    job = build_hf_job(cfg, st.mode, ROOT / "build" / "hf", stage=st.name, results_repo=RESULTS_REPO,
                       policy_path=policy, n_action_steps=st.n_action_steps, rename_map=st.rename_map,
                       env_type=st.env_type, n_episodes=st.n_episodes, extras=st.extras,
                       task_ids=plus_task_ids(st.plus_ids) if st.env_type == "libero_plus" else None,
                       long=st.flavor_key == "eval_long")
    info = submit_once(api, str(job.script), image=HF_IMAGE, flavor=job.flavor, timeout=job.timeout,
                       secrets={"HF_TOKEN": token}, name=job.name)
    say(f"{st.name}: launched {info.id} on {job.flavor} ({job.timeout} max) {info.url}")
    return {"job_id": info.id, "url": info.url, "config": cfg_name, "flavor": job.flavor,
            "timeout": job.timeout, "launched": time.strftime("%Y-%m-%dT%H:%M:%S")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=15.0,
                    help="USD; refuse to start if the pending stages' worst case exceeds it")
    ap.add_argument("--until", help="stop after this stage")
    args = ap.parse_args()

    state = load_state()
    pending = [s for s in STAGES if not state.get(s.name, {}).get("done")]
    worst = worst_case_cost(pending)
    say(f"worst-case bill for the {len(pending)} pending stages: ${worst:.2f} (cap ${args.cap:.2f})")
    if worst > args.cap:
        raise SystemExit("worst case exceeds the cap; shorten timeouts in vlaexp.launch.HF_FLAVOR")
    api, token = HfApi(), get_token()
    if not token:
        raise SystemExit("not logged in: run `uvx hf auth login`")

    for st in STAGES:
        rec = state.setdefault(st.name, {})
        if rec.get("done"):
            continue
        while True:
            if "job_id" not in rec:
                rec |= launch(api, token, st, state)
                save_state(state)
            else:
                say(f"{st.name}: waiting on already-launched {rec['job_id']}")
            rec["status"], message = wait(api, rec["job_id"])
            if not (image_pull_failed(rec["status"], message) and rec.get("pull_retries", 0) < 5):
                break
            say(f"  image pull failed before the job started ({message[:100]}); relaunching in 5 min")
            rec["pull_retries"] = rec.get("pull_retries", 0) + 1
            del rec["job_id"]
            save_state(state)
            time.sleep(300)
        out = fetch_outputs(api, st.name, rec["job_id"])
        log = (out / "log.txt").read_text() if (out / "log.txt").exists() else ""
        if rec["status"] != "COMPLETED" or f"STAGE OK {st.name}" not in log:
            save_state(state)
            tail = ((out / "job_log.txt").read_text().splitlines() or ["(no output)"])[-25:]
            raise SystemExit(f"{st.name} failed ({rec['status']}); logs in {out}\n" + "\n".join(tail))

        if st.mode == "smoke":
            b = parse_smoke_log(log)
            rec["budget"] = b | {"steps": step_budget(b["steps_per_sec"])}
            for c in ABC:
                p = CONFIGS / f"{c}.toml"
                p.write_text(apply_budget(p.read_text(), rec["budget"]["steps"], b["batch_size"], b["precision"]))
            say(f"  budget written to configs: {rec['budget']}")
        elif st.mode == "eval":
            rec["success"] = success_rate(out / f"eval_{rec['config']}" / "eval_info.json")
            say(f"  {st.name}: success {rec['success']:.1%}")
        rec["done"] = True
        save_state(state)
        if st.name == args.until:
            break
    say("pipeline finished")


if __name__ == "__main__":
    main()
