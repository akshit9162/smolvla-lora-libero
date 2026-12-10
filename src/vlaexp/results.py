"""Aggregate lerobot-eval `eval_info.json` files into comparable rows with Wilson intervals."""

import json
import math
from pathlib import Path


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("wilson interval needs n > 0")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def parse_eval_info(path: Path) -> dict[str, list[bool]]:
    """'<suite>/<task_id>' -> per-episode success, from the per_task section."""
    info = json.loads(Path(path).read_text())
    return {
        f"{t['task_group']}/{t['task_id']}": [bool(s) for s in t["metrics"]["successes"]]
        for t in sorted(info["per_task"], key=lambda t: (t["task_group"], t["task_id"]))
    }


def summarize(runs: dict[str, Path]) -> list[dict]:
    rows = []
    for run, path in runs.items():
        tasks = parse_eval_info(path)
        flat = [s for eps in tasks.values() for s in eps]
        k, n = sum(flat), len(flat)
        overall = json.loads(Path(path).read_text())["overall"]
        # Recomputed from episodes; must agree with what lerobot-eval itself reported.
        for key, ours in (("n_success", k), ("n_episodes", n)):
            if overall.get(key) is not None and overall[key] != ours:
                raise ValueError(f"{run}: {key} in file is {overall[key]}, per-episode list gives {ours}")
        rows.append(
            {
                "run": run,
                "n": n,
                "successes": k,
                "success_pc": 100 * k / n,
                "ci95": wilson(k, n),
                "per_task_pc": {t: 100 * sum(e) / len(e) for t, e in tasks.items()},
                "eval_ep_s": overall.get("eval_ep_s"),
            }
        )
    return rows


def to_markdown(rows: list[dict]) -> str:
    lines = ["| run | episodes | success % | 95% CI | s / episode |", "|---|---|---|---|---|"]
    for r in rows:
        lo, hi = r["ci95"]
        sec = f"{r['eval_ep_s']:.1f}" if r.get("eval_ep_s") is not None else "–"
        lines.append(f"| {r['run']} | {r['n']} | {r['success_pc']:.1f} | {100 * lo:.1f}–{100 * hi:.1f} | {sec} |")
    tasks = sorted({t for r in rows for t in r["per_task_pc"]})
    if tasks:
        lines += ["", "| run | " + " | ".join(t.split("/")[-1] for t in tasks) + " |", "|---|" + "---|" * len(tasks)]
        for r in rows:
            cells = " | ".join(f"{r['per_task_pc'].get(t, float('nan')):.0f}" for t in tasks)
            lines.append(f"| {r['run']} | {cells} |")
    return "\n".join(lines) + "\n"
