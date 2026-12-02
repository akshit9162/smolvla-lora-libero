"""uv run python scripts/summarize.py results/ --out results/summary.md

Every results/<run>/eval_info.json becomes one row.
"""

import argparse
from pathlib import Path

from vlaexp.results import summarize, to_markdown


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/summary.md"))
    args = ap.parse_args()
    runs = {p.parent.name: p for p in sorted(args.root.glob("*/eval_info.json"))}
    if not runs:
        raise SystemExit(f"no */eval_info.json under {args.root}")
    md = to_markdown(summarize(runs))
    args.out.write_text(md)
    print(md)


if __name__ == "__main__":
    main()
