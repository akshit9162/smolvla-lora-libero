"""LIBERO-plus robustness subset: a stratified sample of perturbed variants and per-category results.

Upstream's `task_classification.json` labels each registered variant (1-based `id`, in registry order)
with one of seven perturbation categories. LeRobot's `--env.task_ids` indexes the same registry from 0.
"""

import random
import re
from collections import defaultdict

# Everything from the first perturbation marker on is the variant; what precedes it is the original task.
_SUFFIX = re.compile(r"_(?:table|tb|view|language|light|add|noise|level\d+)_.*$")


def base_task(name: str) -> str:
    return _SUFFIX.sub("", name)


def stratified_sample(entries: list[dict], per_cell: int, seed: int) -> list[dict]:
    """`per_cell` variants from every (category, original task) cell, chosen with a seeded RNG."""
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in entries:
        cells[(e["category"], base_task(e["name"]))].append(e)
    rng = random.Random(seed)
    sample = []
    for (category, base), members in sorted(cells.items()):
        if len(members) < per_cell:
            raise ValueError(f"cell ({category}, {base}) has only {len(members)} variants, need {per_cell}")
        for e in sorted(rng.sample(sorted(members, key=lambda m: m["id"]), per_cell), key=lambda m: m["id"]):
            sample.append(
                {
                    "task_id": e["id"] - 1,
                    "category": category,
                    "base_task": base,
                    "difficulty": e["difficulty_level"],
                    "name": e["name"],
                }
            )
    return sorted(sample, key=lambda s: s["task_id"])


def category_table(per_task: dict[str, list[bool]], sample: list[dict]) -> dict[str, tuple[int, int]]:
    """category -> (successes, episodes), from parse_eval_info output keyed '<suite>/<task_id>'."""
    by_id = {int(k.rsplit("/", 1)[1]): v for k, v in per_task.items()}
    missing = [s["task_id"] for s in sample if s["task_id"] not in by_id]
    if missing:
        raise ValueError(f"eval is missing sampled task ids {missing[:10]}")
    table: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for s in sample:
        eps = by_id[s["task_id"]]
        table[s["category"]][0] += sum(eps)
        table[s["category"]][1] += len(eps)
    return {c: (k, n) for c, (k, n) in sorted(table.items())}
