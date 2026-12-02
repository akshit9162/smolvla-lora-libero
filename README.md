# SmolVLA on LIBERO: full fine-tuning vs LoRA on a free GPU

**Question.** With the compute a student actually has (one free Kaggle T4, ≤ 30 GPU-hours a week), how does
LeRobot's default SmolVLA fine-tune compare with LoRA at two ranks on LIBERO-Spatial, and how much does the
action-chunk execution length matter at test time?

> Status: harness, configs, Kaggle runner and analysis are built and tested. **Results are pending the GPU runs**
> (see [Reproduce](#reproduce)). Every number below marked _pending_ will be filled from `results/`, not by hand.

## Setup

| | |
|---|---|
| Base model | [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base) (0.45 B) |
| Data | [`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero) @ `a1aaacb`, all 1,693 episodes (MP4, 1.9 GB) |
| Eval | LIBERO-Spatial, 10 tasks × 10 episodes, eval seed 0, binary success, 95 % Wilson intervals |
| Library | LeRobot @ [`51d8341`](https://github.com/huggingface/lerobot/commit/51d8341111b07a7a57e5b27efd8bdea993aa50dd) (native `--peft.*` LoRA) |
| Hardware | Kaggle T4 16 GB; precision and batch from the smoke probe (_pending_) |
| Training seed | 1000 for every run |

Runs in one comparison group share seed, steps, batch size and precision; `check_group` refuses configs that
do not (`src/vlaexp/config.py`).

| Run | What trains | LR (peak → decay) |
|---|---|---|
| A `a_default` | LeRobot default: action expert, VLM frozen | 1e-4 → 2.5e-6 |
| B `b_lora_r64` | LoRA r = 64 on LM-expert q/v + state/action projections | 1e-3 → 1e-4 |
| C `c_lora_r8` | LoRA r = 8, same targets | 1e-3 → 1e-4 |

## 1. Harness parity

Before trusting our own numbers, we evaluate the public `lerobot/smolvla_libero` checkpoint with the paper's
protocol. The SmolVLA paper (arXiv 2506.01844, Table 2) reports **90 %** on LIBERO-Spatial for the 0.45 B model and
re-plans after every executed action, which is `n_action_steps=1` in LeRobot. Details: [`docs/parity.md`](docs/parity.md).

| | Spatial success | 95 % CI |
|---|---|---|
| Paper | 90 % | – |
| Our harness | _pending_ | _pending_ |

## 2. Default fine-tune vs LoRA

_pending_: `results/summary.md` (success %, 95 % CI, trainable parameters, steps, GPU-hours).

## 3. Action-chunk execution length

Best of A/B/C evaluated with `n_action_steps` ∈ {1, 10, 50}: re-plan every action (paper), every 10,
or execute the whole 50-action chunk (LeRobot default). _pending_.

## How to read the results

- Each success rate is over 100 episodes; a 95 % Wilson interval at 80 % is roughly ±8 points. **Overlapping
  intervals are reported as "no difference shown"**, not as a win.
- Intervals cover which episodes were drawn, not training-seed variance: with one training seed per run,
  a real difference between recipes needs a gap well outside the intervals.
- Our step budget is far below the paper's 100 k steps at batch 64, so absolute numbers are expected to sit
  below 90 %; the comparison is between recipes at an equal, small budget.

## Reproduce

One-time Kaggle setup: [`docs/kaggle-notes.md`](docs/kaggle-notes.md). Then:

```bash
uv sync
uv run pytest -q                                                          # 28 tests, < 1 s
uv run python scripts/launch.py --config configs/smoke.toml --mode smoke  # probe batch/precision, resume, EGL
# set steps / batch_size / precision in configs/{a,b,c}_*.toml from the smoke log, then:
for r in a_default b_lora_r64 c_lora_r8; do uv run python scripts/launch.py --config configs/$r.toml --mode train; done
uv run python scripts/launch.py --config configs/a_default.toml --mode eval --policy-path akshitgupta9162/smolvla-a-default
uv run python scripts/summarize.py results/ --out results/summary.md
```

Each Kaggle kernel installs the pinned LeRobot into a Python 3.12 venv (LeRobot needs ≥ 3.12), mirrors
`checkpoints/last` to a private Hub repo every 15 minutes, and resumes from it if a 12-hour session is cut off.

## Layout

```
configs/          one TOML per run (hash-named outputs)
kaggle/           run_kernel.py — the standalone script each Kaggle kernel runs
scripts/          launch.py (build + push a kernel), summarize.py (results table)
src/vlaexp/       config rendering, kernel building, result aggregation
docs/             kaggle-notes.md (setup, budget, GPU-hours), parity.md
```
