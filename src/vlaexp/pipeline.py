"""The run order on HF Jobs, the smoke -> step-budget rule, and the worst-case bill."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from vlaexp.launch import HF_FLAVOR, HF_PRICE_PER_HOUR

PARITY_POLICY = "lerobot/smolvla_libero"
# LeRobot's own LIBERO parity mapping (benchmarks/benchmarks.yaml at the pinned commit): the public
# checkpoint was trained on camera1/camera2; our runs train on the dataset's own names and need none.
LIBERO_TO_SMOLVLA = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}
PI05_POLICY = "lerobot/pi05_libero_finetuned_v044"  # LeRobot docs: 97 % Spatial at n_action_steps=10
PLUS_SAMPLE = Path(__file__).resolve().parents[2] / "configs" / "libero_plus_sample.json"
TRAIN_HOURS = 1.5  # of the 2 h train timeout; the rest covers install, dataset download, final push
STEP_CAP = 30000


@dataclass(frozen=True)
class Stage:
    name: str
    mode: str  # smoke | train | eval
    config: str | None  # configs/<config>.toml; None = the best of A/B/C, decided at run time
    policy: str | None = None  # eval: hub id; None = the config's own hub_repo
    n_action_steps: int | None = None
    rename_map: dict | None = None
    env_type: str = "libero"  # libero | libero_plus (the committed stratified sample of variants)
    n_episodes: int = 10  # per task; LIBERO-plus runs each sampled variant once
    extras: tuple[str, ...] = ()  # extra LeRobot pip extras for the policy (pi05 -> "pi")
    plus_ids: int | None = None  # LIBERO-plus: first N sampled ids only (None = all)

    @property
    def flavor_key(self) -> str:
        return "eval_long" if self.env_type == "libero_plus" and self.plus_ids is None else self.mode


STAGES = (
    Stage("smoke", "smoke", "smoke"),
    Stage("parity", "eval", "a_default", PARITY_POLICY, 1, LIBERO_TO_SMOLVLA),  # paper protocol: re-plan every action
    Stage("train_a", "train", "a_default"),
    Stage("train_b", "train", "b_lora_r64"),
    Stage("train_c", "train", "c_lora_r8"),
    Stage("eval_a", "eval", "a_default", None, 1),
    Stage("eval_b", "eval", "b_lora_r64", None, 1),
    Stage("eval_c", "eval", "c_lora_r8", None, 1),
    Stage("chunk_10", "eval", None, None, 10),  # chunk 1 = the best run's own eval above
    Stage("chunk_50", "eval", None, None, 50),
    # Robustness on LIBERO-plus, plus a current large VLA for scale. Same sampled variants for every model,
    # all re-planning every 10 actions (pi0.5's documented setting; for SmolVLA A on LIBERO it scored within
    # noise of every-action re-planning at a third of the time, which the serial LIBERO-plus runs need).
    Stage("plus_smoke", "eval", "a_default", None, 1, env_type="libero_plus", n_episodes=1, plus_ids=3),
    Stage("plus_a", "eval", "a_default", None, 10, env_type="libero_plus", n_episodes=1),
    Stage("pi05", "eval", "a_default", PI05_POLICY, 10, extras=("pi",)),
    Stage("plus_pi05", "eval", "a_default", PI05_POLICY, 10, env_type="libero_plus", n_episodes=1, extras=("pi",)),
    Stage("plus_b", "eval", "b_lora_r64", None, 10, env_type="libero_plus", n_episodes=1),
    Stage("plus_c", "eval", "c_lora_r8", None, 10, env_type="libero_plus", n_episodes=1),
    Stage("plus_parity", "eval", "a_default", PARITY_POLICY, 10, LIBERO_TO_SMOLVLA, "libero_plus", 1),
    # LIBERO baselines at the same re-planning rate, so each LIBERO-plus drop compares like with like.
    Stage("eval_b_c10", "eval", "b_lora_r64", None, 10),
    Stage("eval_c_c10", "eval", "c_lora_r8", None, 10),
)


def plus_task_ids(n: int | None = None) -> list[int]:
    ids = [v["task_id"] for v in json.loads(PLUS_SAMPLE.read_text())["variants"]]
    return ids[:n] if n else ids


def _hours(timeout: str) -> float:
    value, unit = float(timeout[:-1]), timeout[-1]
    return value * {"s": 1 / 3600, "m": 1 / 60, "h": 1, "d": 24}[unit]


def worst_case_cost(stages=STAGES) -> float:
    """Every job is killed at its timeout, so this bounds the bill (USD) for one pass with no retries."""
    total = 0.0
    for s in stages:
        flavor, timeout = HF_FLAVOR[s.flavor_key]
        total += _hours(timeout) * HF_PRICE_PER_HOUR[flavor]
    return total


def _find(pattern: str, log: str, tag: str) -> str:
    m = re.search(pattern, log)
    if m is None:
        raise ValueError(f"smoke log has no {tag} line")
    return m.group(1)


def parse_smoke_log(log: str) -> dict:
    if "SMOKE OK" not in log:
        raise ValueError("smoke log has no SMOKE OK line: the smoke stage did not finish")
    probe = json.loads(_find(r"PROBE (\{.*\})", log, "PROBE"))
    sps = float(_find(r"THROUGHPUT steps_per_sec=([0-9.]+)", log, "THROUGHPUT"))
    mp = probe["mixed_precision"]
    return {"batch_size": probe["batch_size"], "precision": "fp32" if mp == "no" else mp, "steps_per_sec": sps}


def step_budget(steps_per_sec: float) -> int:
    return min(STEP_CAP, int(TRAIN_HOURS * 3600 * steps_per_sec))


def apply_budget(text: str, steps: int, batch_size: int, precision: str) -> str:
    """Replace the PENDING steps / batch_size / precision lines of a run config."""
    for key, value in (("steps", str(steps)), ("batch_size", str(batch_size)), ("precision", f'"{precision}"')):
        text, n = re.subn(rf"(?m)^{key} = .*$", f"{key} = {value}  # from the smoke test", text)
        if n != 1:
            raise ValueError(f"config has {n} '{key} =' lines")
    return text


def pick_best(success: dict[str, float]) -> str:
    """Highest success rate; ties go to the earlier run (A before B before C)."""
    return max(success, key=lambda run: success[run])


def image_pull_failed(stage: str, message: str) -> bool:
    """Docker Hub rate limits (429) fail the job before it starts, so relaunching costs nothing."""
    return stage == "ERROR" and ("pulling image" in message or "ErrImagePull" in message)
