import json
from pathlib import Path

import pytest

from vlaexp.results import parse_eval_info, summarize, to_markdown, wilson

FIX = Path(__file__).parent / "fixtures" / "eval_info_sample.json"


def test_wilson_known_value():
    lo, hi = wilson(90, 100)
    assert (round(lo, 3), round(hi, 3)) == (0.826, 0.945)


def test_wilson_edges():
    assert wilson(0, 10)[0] == 0.0
    assert wilson(10, 10)[1] == 1.0


def test_wilson_rejects_empty():
    with pytest.raises(ValueError):
        wilson(0, 0)


def test_parse_fixture():
    assert parse_eval_info(FIX) == {"libero_spatial/0": [True, False], "libero_spatial/1": [True, True]}


def test_summarize_matches_lerobot_overall(tmp_path: Path):
    row = summarize({"a": FIX})[0]
    overall = json.loads(FIX.read_text())["overall"]
    assert row["run"] == "a" and row["n"] == 4 and row["successes"] == 3
    assert row["success_pc"] == overall["pc_success"]
    assert [round(100 * x, 2) for x in row["ci95"]] == overall["pc_success_ci95"]
    assert row["per_task_pc"] == {"libero_spatial/0": 50.0, "libero_spatial/1": 100.0}


def test_summarize_flags_disagreement_with_lerobot(tmp_path: Path):
    data = json.loads(FIX.read_text())
    data["overall"]["n_success"] = 4  # file contradicts its own per-episode list
    bad = tmp_path / "eval_info.json"
    bad.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="n_success"):
        summarize({"bad": bad})


def test_markdown_has_one_row_per_run():
    overall_table, per_task_table = to_markdown(summarize({"a": FIX, "b": FIX})).split("\n\n")
    assert overall_table.count("\n| a |") == 1 and overall_table.count("\n| b |") == 1
    assert "95% CI" in overall_table and "| a | 50 | 100 |" in per_task_table
