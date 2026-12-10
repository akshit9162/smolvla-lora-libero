from collections import Counter

import pytest

from vlaexp.config import render_eval_cmd
from vlaexp.robustness import base_task, category_table, stratified_sample

BASE = "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate"
SUFFIXES = {
    "Background Textures": "_table_{i}",
    "Robot Initial States": "_view_0_0_100_0_0_initstate_{i}",
    "Camera Viewpoints": "_view_0_0_100_2_{i}_initstate_0",
    "Language Instructions": "_language_{i}_view_0_0_100_0_0_initstate_0",
    "Sensor Noise": "_view_0_0_100_0_0_initstate_0_noise_{i}",
    "Objects Layout": "_add_{i}",
    "Light Conditions": "_light_{i}",
}


def _entries(n_bases=2, per=5):
    out, uid = [], 1
    for b in range(n_bases):
        for cat, suf in SUFFIXES.items():
            for i in range(per):
                out.append(
                    {"id": uid, "name": f"{BASE}{b}" + suf.format(i=i), "category": cat, "difficulty_level": 1 + i % 5}
                )
                uid += 1
    return out


def test_base_task_strips_every_perturbation_suffix():
    for suf in SUFFIXES.values():
        assert base_task(BASE + suf.format(i=7)) == BASE
    assert base_task(BASE + "_level5_sample4") == BASE
    assert base_task(BASE + "_tb_6") == BASE


def test_sample_is_stratified_and_zero_based():
    sample = stratified_sample(_entries(), per_cell=3, seed=0)
    cells = Counter((s["category"], s["base_task"]) for s in sample)
    assert set(cells.values()) == {3} and len(cells) == 7 * 2
    ids = {e["id"] for e in _entries()}
    assert all(s["task_id"] + 1 in ids for s in sample)  # registry index = classification id - 1


def test_sample_is_deterministic_per_seed():
    assert stratified_sample(_entries(), 3, seed=0) == stratified_sample(_entries(), 3, seed=0)
    assert stratified_sample(_entries(), 3, seed=0) != stratified_sample(_entries(), 3, seed=1)


def test_sample_refuses_thin_cells():
    with pytest.raises(ValueError, match="only 2"):
        stratified_sample(_entries(per=2), per_cell=3, seed=0)


def test_category_table_counts_successes_per_category():
    sample = [{"task_id": 0, "category": "A"}, {"task_id": 1, "category": "A"}, {"task_id": 5, "category": "B"}]
    per_task = {"libero_spatial/0": [True], "libero_spatial/1": [False], "libero_spatial/5": [True]}
    assert category_table(per_task, sample) == {"A": (1, 2), "B": (1, 1)}


def test_category_table_rejects_missing_tasks():
    with pytest.raises(ValueError, match="missing"):
        category_table({"libero_spatial/0": [True]}, [{"task_id": 0, "category": "A"}, {"task_id": 1, "category": "A"}])


def test_plus_eval_cmd_selects_variants_one_episode_each():
    argv = render_eval_cmd("p", seed=0, n_episodes=1, batch_size=1, env_type="libero_plus", task_ids=[4, 9])
    assert "--env.type=libero_plus" in argv and "--env.task_ids=[4,9]" in argv
    assert "--eval.n_episodes=1" in argv and "--eval.batch_size=1" in argv
