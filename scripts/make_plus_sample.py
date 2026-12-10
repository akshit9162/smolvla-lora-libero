"""Write configs/libero_plus_sample.json: the LIBERO-plus Spatial variants every robustness eval runs.

uv run python scripts/make_plus_sample.py [--per-cell 3] [--seed 0]

The classification comes from the LIBERO-plus fork at the SHA LeRobot's simulator image pins, so the
registry indices match what `--env.task_ids` selects inside the job.
"""

import argparse
import json
import urllib.request
from collections import Counter
from pathlib import Path

from vlaexp.robustness import stratified_sample

FORK_SHA = "4976dc30028e805ff8094b55501d532c48fec182"  # LeRobot docker/Dockerfile.sim LIBERO_PLUS_SHA
URL = f"https://raw.githubusercontent.com/sylvestf/LIBERO-plus/{FORK_SHA}/libero/libero/benchmark/task_classification.json"
OUT = Path(__file__).resolve().parents[1] / "configs" / "libero_plus_sample.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with urllib.request.urlopen(URL, timeout=60) as r:
        entries = json.load(r)["libero_spatial"]
    sample = stratified_sample(entries, args.per_cell, args.seed)
    OUT.write_text(
        json.dumps(
            {
                "fork_sha": FORK_SHA,
                "suite": "libero_spatial",
                "per_cell": args.per_cell,
                "seed": args.seed,
                "variants": sample,
            },
            indent=1,
        )
    )
    print(f"{len(sample)} variants -> {OUT}")
    print(Counter(s["category"] for s in sample))
    print("difficulty", sorted(Counter(s["difficulty"] for s in sample).items()))


if __name__ == "__main__":
    main()
