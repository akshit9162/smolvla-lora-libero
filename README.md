# SmolVLA on LIBERO: full fine-tuning vs LoRA on a free GPU

[![CI](https://github.com/akshit9162/smolvla-lora-libero/actions/workflows/ci.yml/badge.svg)](https://github.com/akshit9162/smolvla-lora-libero/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Question.** On a small, fixed compute budget (≈ 1.2 A100-hours per run, under $15 for the whole study), how does
LeRobot's default SmolVLA fine-tune compare with LoRA at two ranks on LIBERO-Spatial, and how much does the
action-chunk execution length matter at test time?

**Answer (one training seed, 100 episodes per number).**
- The default recipe (train the 100 M-parameter action expert) reaches **77 %**; LoRA r = 64 reaches **57 %** and
  LoRA r = 8 **49 %**. Both LoRA gaps sit outside the 95 % intervals, so at this budget LoRA trades ~20–28 points
  of success for 34–270× fewer trainable parameters and ~0.9 GB less GPU memory, with no speed gain.
- Re-planning after every action matters: the same model drops from 77 % (chunk 1) to 72 % (10) to **51 %** (50,
  LeRobot's default), while each episode gets ~3× faster.
- Our harness scores the public `lerobot/smolvla_libero` checkpoint at **77 %** against the paper's 90 %, so
  absolute numbers here are ~13 points below the paper's protocol; see [§1](#1-harness-parity).
- On LIBERO-Plus (camera, lighting, background, layout, language and sensor-noise variants of the same tasks),
  every SmolVLA run collapses: our default fine-tune falls from 72 % to **18 %**, LoRA r = 8 to **2 %**, and the
  public checkpoint to **40 %**. π0.5 scores **98 %** on the clean suite and **94 %** on the variants. See
  [§4](#4-robustness-libero-plus).

All numbers come from `results/` (`results/summary.md`, `results/pipeline_state.json`), not typed by hand.

## Setup

| | |
|---|---|
| Base model | [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base) (0.45 B) |
| Data | [`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero) @ `a1aaacb`, all 1,693 episodes (MP4, 1.9 GB) |
| Eval | LIBERO-Spatial, 10 tasks × 10 episodes, eval seed 0, binary success, 95 % Wilson intervals |
| Library | LeRobot @ [`51d8341`](https://github.com/huggingface/lerobot/commit/51d8341111b07a7a57e5b27efd8bdea993aa50dd) (native `--peft.*` LoRA) |
| Hardware | Hugging Face Jobs: training on one A100 80 GB, evaluation on one L4 |
| Budget | 9,012 steps × batch 64, bf16 (from the smoke probe: 1.5 h at the measured 1.67 steps/s) |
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
| Our harness | **77 %** | 67.8–84.2 |

The interval excludes 90 %, so the harness does **not** reproduce the paper's number. The gap is concentrated in
one task (task 5: 0/10, the other nine average 86 %). Likely causes, none verified: the paper reports no seeds;
the public checkpoint may not be the paper's exact weights; it expects `camera1/camera2` names that we map from
LIBERO's `image/image2` with LeRobot's own `--rename_map`; and the simulator package (`hf-libero` 0.1.5) may differ
from the paper's. Our runs A/B/C share this harness, so the comparison between them is unaffected.

## 2. Default fine-tune vs LoRA

All three at 9,012 steps × batch 64 (≈ 2.1 epochs), bf16, seed 1000, evaluated with `n_action_steps=1`.

| Run | Trainable params | Final train loss | Peak GPU mem | Train time (A100) | Spatial success | 95 % CI |
|---|---|---|---|---|---|---|
| A default | 99.9 M | 0.373 | 12.9 GB | 1 h 13 m | **77 %** | 67.8–84.2 |
| B LoRA r = 64 | 2.97 M | 0.394 | 12.1 GB | 1 h 13 m | 57 % | 47.2–66.3 |
| C LoRA r = 8 | 0.37 M | 0.444 | 12.0 GB | 1 h 13 m | 49 % | 39.4–58.7 |

Per task (% of 10 episodes):

| Run | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| parity (public ckpt) | 90 | 100 | 100 | 90 | 70 | 0 | 90 | 80 | 60 | 90 |
| A default | 80 | 100 | 80 | 90 | 90 | 30 | 90 | 90 | 60 | 60 |
| B LoRA r = 64 | 70 | 70 | 60 | 20 | 50 | 60 | 60 | 100 | 50 | 30 |
| C LoRA r = 8 | 70 | 50 | 90 | 30 | 20 | 40 | 30 | 90 | 40 | 30 |

A vs B and A vs C are outside the intervals; B vs C overlap, so **no difference is shown between the two ranks**.
LoRA does not make training faster here: the frozen VLM's forward and backward passes dominate step time, and
memory drops by under 1 GB because activations, not optimizer state, fill the GPU. Training loss tracks the
ranking (0.373 < 0.394 < 0.444), which suggests LoRA is under-fitting at this step count rather than
over-fitting.

## 3. Action-chunk execution length

Best of A/B/C evaluated with `n_action_steps` ∈ {1, 10, 50}: re-plan every action (paper), every 10,
or execute the whole 50-action chunk (LeRobot default). Best run = A.

| `n_action_steps` | Success | 95 % CI | Seconds / episode (L4, batch 10) |
|---|---|---|---|
| 1 (paper) | **77 %** | 67.8–84.2 | 14.9 |
| 10 | 72 % | 62.5–79.9 | 5.6 |
| 50 (LeRobot default) | 51 % | 41.3–60.6 | 5.2 |

Chunk 10 is within noise of chunk 1 at a third of the inference cost. Chunk 50 is clearly worse, so evaluating
SmolVLA with LeRobot's default `n_action_steps` alone under-reports it by ~26 points on this suite.

## 4. Robustness: LIBERO-Plus

[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) perturbs the LIBERO tasks along seven axes. Its Spatial
suite has 2,402 variants; we evaluate a stratified sample of 210 (3 per category × base task, seed 0,
`configs/libero_plus_sample.json`), one episode each, at `n_action_steps` = 10 on an L4. The same 210 variants
are used for every model, so the comparison between models is paired.

| Model | Background | Camera | Language | Light | Layout | Initial state | Noise | All 210 (95 % CI) |
|---|---|---|---|---|---|---|---|---|
| π0.5 (`lerobot/pi05_libero_finetuned_v044`) | 29/30 | 26/30 | 29/30 | 30/30 | 27/30 | 28/30 | 29/30 | 94 % (90–97) |
| SmolVLA public (`lerobot/smolvla_libero`) | 17/30 | 10/30 | 7/30 | 21/30 | 8/30 | 11/30 | 11/30 | 40 % (34–47) |
| A: default fine-tune | 12/30 | 4/30 | 0/30 | 9/30 | 5/30 | 5/30 | 3/30 | 18 % (13–24) |
| B: LoRA r = 64 | 5/30 | 2/30 | 1/30 | 2/30 | 6/30 | 3/30 | 1/30 | 10 % (6–14) |
| C: LoRA r = 8 | 3/30 | 0/30 | 0/30 | 1/30 | 0/30 | 0/30 | 0/30 | 2 % (1–5) |

The same models on the clean suite at `n_action_steps` = 10 (100 episodes each): π0.5 98 %, A 72 %, B 55 %,
C 41 %.

- The recipe ranking from §2 holds, and the gaps widen: A keeps a quarter of its clean success, B a sixth, and C
  almost nothing.
- Our fine-tune scores 0/30 on rephrased instructions while succeeding on the original sentences, which
  suggests it keys on the exact strings. The public checkpoint, trained for many more steps (the paper reports
  100 k against our 9 k), gets 7/30.
- Language, camera and layout are the hardest categories for SmolVLA; lighting and background the easiest.
- π0.5 loses 4 points. On this benchmark, the gap between it and SmolVLA is much larger off the training
  distribution than on it.
- Each category cell is 30 episodes, so a cell's 95 % interval is about ±15 points. Read single cells as
  direction, not size.

LIBERO-Plus needed two fixes to run on current NumPy: its fog noise used `np.float_` (removed in NumPy 2) and a
256-pixel fog map that cannot be broadcast onto our 360-pixel frames. `kaggle/run_kernel.py` patches both at
install time and refuses to run if the fork's code has changed.

## 5. Where this sits

SmolVLA was chosen because a full fine-tune fits in about an A100-hour, which is the budget this study is about.
It is a 0.45 B model from 2025. π0.5, built on the 3 B PaliGemma VLM, is the current-generation baseline here,
and it nearly saturates clean LIBERO-Spatial (98 %). Clean LIBERO no longer separates strong models;
the perturbed variants do. The useful result of this repository is therefore the comparison between budget
recipes, and the robustness gap they leave, rather than any absolute score.

## How to read the results

- Each success rate is over 100 episodes; a 95 % Wilson interval at 80 % is roughly ±8 points. **Overlapping
  intervals are reported as "no difference shown"**, not as a win.
- Intervals cover which episodes were drawn, not training-seed variance: with one training seed per run,
  a real difference between recipes needs a gap well outside the intervals.
- Our step budget is far below the paper's 100 k steps at batch 64, so absolute numbers are expected to sit
  below 90 %; the comparison is between recipes at an equal, small budget.

## Reproduce

Needs a Hugging Face account with Jobs access (`uvx hf auth login`). Each stage is a self-contained uv script
run on HF Jobs (`HfApi.run_uv_job`) in LeRobot's GPU image, pinned by digest; it installs the pinned LeRobot
into its own Python 3.12 venv, mirrors `checkpoints/last` to a private Hub repo every 15 minutes, resumes from
it if restarted, and uploads its log and `eval_info.json` to a private results dataset.

```bash
uv sync
uv run pytest -q                    # 65 tests, < 1 s
uv run ruff check . && uv run mypy  # lint and types; CI runs both plus the tests
uv run python scripts/pipeline.py   # smoke -> parity -> train A/B/C -> eval A/B/C -> chunk 10/50 -> LIBERO-Plus + π0.5
```

`scripts/pipeline.py` prints the worst-case bill first (every job killed at its timeout: $25.32) and refuses to
start above `--cap` (default $30). It writes the smoke probe's batch size, precision and step budget into
`configs/{a,b,c}_*.toml`, keeps state in `results/pipeline_state.json` so a re-run never pays for a stage twice,
relaunches only Docker Hub image-pull failures (which cost nothing), and stops on any other failure. The actual
run took ~8.5 hours end to end and an estimated ~$13 of compute (from job durations × list price).

The original Kaggle runner (`scripts/launch.py`, `docs/kaggle-notes.md`) still builds kernels for a free T4.

## Layout

```
configs/          one TOML per run (hash-named outputs)
kaggle/           run_kernel.py — the standalone script every job runs (Kaggle kernel or HF Jobs uv script)
scripts/          pipeline.py (all stages on HF Jobs), launch.py (one Kaggle kernel), summarize.py
src/vlaexp/       config rendering, job building, stage plan + budget, result aggregation
results/          summary.md, pipeline_state.json, hf/<stage>/ (log.txt, eval_info.json)
docs/             parity.md, kaggle-notes.md
```
