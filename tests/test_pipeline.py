from pathlib import Path

import pytest

from vlaexp.pipeline import STAGES, apply_budget, parse_smoke_log, pick_best, step_budget, worst_case_cost

SMOKE_LOG = """
[04:10:00] PROBE {"batch_size": 64, "mixed_precision": "bf16", "steps_per_sec": 2.0, "peak_mem_gb": 40.1}
[04:30:00] THROUGHPUT steps_per_sec=2.5 peak_mem_gb=40.0
[04:50:00] SMOKE OK
"""


def test_parse_smoke_log():
    assert parse_smoke_log(SMOKE_LOG) == {"batch_size": 64, "precision": "bf16", "steps_per_sec": 2.5}


def test_parse_smoke_log_requires_ok():
    with pytest.raises(ValueError, match="SMOKE OK"):
        parse_smoke_log(SMOKE_LOG.replace("SMOKE OK", "boom"))


@pytest.mark.parametrize("tag", ["PROBE", "THROUGHPUT"])
def test_parse_smoke_log_names_a_missing_line(tag):
    log = "\n".join(ln for ln in SMOKE_LOG.splitlines() if tag not in ln)
    with pytest.raises(ValueError, match=tag):
        parse_smoke_log(log)


def test_parse_smoke_log_no_amp_means_fp32():
    log = SMOKE_LOG.replace('"mixed_precision": "bf16"', '"mixed_precision": "no"')
    assert parse_smoke_log(log)["precision"] == "fp32"


def test_step_budget_fills_train_hours_and_caps():
    assert step_budget(2.5) == int(1.5 * 3600 * 2.5)  # 13500
    assert step_budget(10.0) == 30000


def test_apply_budget_rewrites_pending_fields():
    src = Path(__file__).resolve().parents[1] / "configs" / "b_lora_r64.toml"
    out = apply_budget(src.read_text(), steps=13500, batch_size=64, precision="bf16")
    assert "steps = 13500" in out and "batch_size = 64" in out and 'precision = "bf16"' in out
    assert "PENDING" not in out and "peft_r = 64" in out


def test_stages_run_in_plan_order():
    # chunk 1 is eval of the best run itself (paper protocol), so only 10 and 50 are new evals
    assert [s.name for s in STAGES] == [
        "smoke",
        "parity",
        "train_a",
        "train_b",
        "train_c",
        "eval_a",
        "eval_b",
        "eval_c",
        "chunk_10",
        "chunk_50",
        "plus_smoke",
        "plus_a",
        "pi05",
        "plus_pi05",
        "plus_b",
        "plus_c",
        "plus_parity",
        "eval_b_c10",
        "eval_c_c10",
    ]


def test_worst_case_spend_fits_cap():
    # every job is killed at its timeout, so the sum of timeouts x hourly price bounds the bill
    first = STAGES[: [s.name for s in STAGES].index("chunk_50") + 1]
    assert worst_case_cost(first) <= 30.0
    robustness = [s for s in STAGES if s not in first]
    assert worst_case_cost(robustness) <= 17.0  # HF credit left after the first pass: $18.49


def test_plus_stages_share_the_committed_sample():
    from vlaexp.pipeline import plus_task_ids

    ids = plus_task_ids()
    assert len(ids) == 210 == len(set(ids)) and ids == sorted(ids)
    plus = [s for s in STAGES if s.env_type == "libero_plus"]
    assert {s.name for s in plus} >= {"plus_a", "plus_b", "plus_c", "plus_pi05"}
    assert all(s.n_action_steps == 10 for s in plus if s.name != "plus_smoke")
    assert all(s.n_episodes == 1 for s in plus if s.name != "plus_smoke")


def test_pick_best_prefers_highest_then_first():
    assert pick_best({"a_default": 0.7, "b_lora_r64": 0.8, "c_lora_r8": 0.8}) == "b_lora_r64"


def test_image_pull_errors_are_free_to_retry():
    from vlaexp.pipeline import image_pull_failed

    msg = 'Job image specification error: Back-off pulling image "docker.io/x": ErrImagePull: 429 Too Many Requests'
    assert image_pull_failed("ERROR", msg)
    assert not image_pull_failed("ERROR", "command failed with exit code 1")
    assert not image_pull_failed("COMPLETED", msg)
