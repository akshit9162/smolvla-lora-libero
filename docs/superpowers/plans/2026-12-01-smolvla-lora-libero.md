# SmolVLA LoRA on LIBERO Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** On a free Kaggle GPU, reproduce a published SmolVLA LIBERO-Spatial result, then compare default fine-tuning against LoRA at two ranks under the same compute budget, plus one eval-time ablation (action-chunk execution length), with confidence intervals.

**Architecture:** The project contains no model code: training and eval are `lerobot-train` / `lerobot-eval` (LeRobot's native `--peft.*` LoRA support). This repo owns (1) versioned run configs rendered into exact CLI commands, (2) a Kaggle kernel runner driven from the Mac via the `kaggle` CLI, with checkpoints pushed to a private HF Hub repo, (3) a results aggregator with Wilson intervals, (4) the writeup.

**Tech Stack:** Python 3.12 (uv) locally for configs/analysis/tests; Kaggle T4 (16 GB) with `lerobot[smolvla,libero,peft]`; `kaggle` CLI; `huggingface_hub`; pytest.

**Spec:** This plan is the spec (agreed in chat 2026-12-01). Purpose: portfolio project for Miko "VLA & World Models Research Scientist" (full vs parameter-efficient fine-tuning, structured ablation, reproducing published results, seed/config tracking).

## Global Constraints

- Compute: Kaggle free tier only — ≤ 30 GPU-h/week, ≤ 12 h per session. Total plan budget ≤ 25 GPU-h.
- No training or LIBERO rollouts on the Mac (8 GB RAM). Mac runs only config rendering, analysis and tests.
- Base model `lerobot/smolvla_base`; dataset `HuggingFaceVLA/libero`; eval suite `libero_spatial`.
- T4 has no bf16: every run uses fp32 or fp16 AMP — whichever the smoke test (Task 2) shows works; record it in every run config.
- Every run config pins: lerobot git commit, seed, steps, batch size, lr, PEFT settings, precision. Outputs are named by config hash.
- Same training seed (1000) and identical step budget across runs A/B/C; eval uses `--seed` 0 with 10 episodes per task × 10 tasks = 100 episodes per checkpoint.
- Secrets (`HF_TOKEN`) only via Kaggle Secrets / local env vars, never in files or command text.
- Commits as akshit9162 <akshitgupta9162@gmail.com>; no Co-Authored-By lines.
- Results are reported as measured, including if LoRA loses or our numbers sit below the paper's.

## Review Focus

- Kaggle session killed mid-run → training resumes from the last pushed checkpoint, not from step 0; tested in Task 2 smoke (kill + resume).
- Headless rendering (EGL) fails on Kaggle → smoke test runs one LIBERO episode before any long training.
- OOM at the chosen batch size → smoke test probes batch 32/16/8 and the configs pin the largest that fits, identical across runs.
- Eval JSON format differs across lerobot versions → aggregator parses the pinned version's real file (fixture captured from Task 3), test in Task 4.
- Comparing runs with different effective step budgets → `render_cmd` refuses configs in one experiment group whose steps/batch differ; test in Task 1.

---

### Task 1: Scaffold + run configs → commands

**Files:**
- Create: `pyproject.toml`, `src/vlaexp/__init__.py`, `src/vlaexp/config.py`, `configs/` (one TOML per run), `tests/test_config.py`, `.gitignore`

**Interfaces:**
- Produces:
  - `@dataclass RunConfig(name, group, lerobot_commit, seed, steps, batch_size, lr, scheduler_decay_lr, precision, peft_r: int | None, peft_alpha: int | None, hub_repo, save_freq)`
  - `load_config(path: Path) -> RunConfig`; `config_hash(cfg) -> str` (first 8 hex of sha256 of the sorted JSON)
  - `render_train_cmd(cfg) -> list[str]` — `lerobot-train` argv: `--policy.path=lerobot/smolvla_base`, `--dataset.repo_id=HuggingFaceVLA/libero`, `--policy.input_features=null`, `--policy.output_features=null`, `--env.type=libero`, `--env.task=libero_spatial`, `--steps`, `--batch_size`, `--seed`, `--save_freq`, `--output_dir=outputs/<name>-<hash>`, `--policy.push_to_hub=true`, `--policy.repo_id=<hub_repo>`; when `peft_r` is set add `--peft.method_type=LORA --peft.r --peft.lora_alpha`
  - `render_eval_cmd(policy_path: str, seed: int, n_episodes: int = 10, n_action_steps: int | None = None) -> list[str]`
  - `check_group(cfgs: list[RunConfig]) -> None` — raises `ValueError` if configs sharing a `group` differ in `steps`, `batch_size`, `seed` or `precision`

- [ ] **Step 1:** `git init`, `uv init --python 3.12 --package`, dev deps `pytest`, `tomli-w`.
- [ ] **Step 2: Failing tests:**
  - `test_lora_flags_present`: cfg with `peft_r=8, peft_alpha=8` → argv contains `--peft.method_type=LORA`, `--peft.r=8`, `--peft.lora_alpha=8`
  - `test_no_peft_flags_for_default`: `peft_r=None` → no arg starts with `--peft`
  - `test_hash_stable_and_sensitive`: same cfg → same hash; changing `seed` → different hash
  - `test_check_group_rejects_mismatched_steps`
  - `test_eval_cmd_action_steps`: `n_action_steps=10` → contains `--policy.n_action_steps=10`
- [ ] **Step 3:** Run `uv run pytest tests/test_config.py -v` → FAIL. **Step 4:** Implement. **Step 5:** → PASS.
- [ ] **Step 6:** Commit `feat: run configs rendered to lerobot commands`.

### Task 2: Kaggle runner + smoke test

**Files:**
- Create: `kaggle/run_kernel.py` (the kernel script), `kaggle/kernel-metadata.json.tmpl`, `scripts/launch.py`, `docs/kaggle-notes.md`

**Interfaces:**
- Consumes: `load_config`, `render_train_cmd`, `render_eval_cmd`
- Produces:
  - `scripts/launch.py --config configs/X.toml --mode {smoke,train,eval} [--policy-path P]` — writes `build/<name>/run_kernel.py` with the rendered argv baked in plus `kernel-metadata.json` (`enable_gpu: true`, `enable_internet: true`, `kernel_type: script`), then `kaggle kernels push -p build/<name>`
  - Kernel behaviour: `pip install "lerobot[smolvla,libero,peft] @ git+https://github.com/huggingface/lerobot@<commit>"`; `export MUJOCO_GL=egl`; read `HF_TOKEN` from `kaggle_secrets.UserSecretsClient`; if the hub repo already has a checkpoint, download it and pass `--resume=true --config_path=...`; run the command; tee logs to `/kaggle/working/log.txt`

- [ ] **Step 1 (user):** Kaggle account phone-verified (needed for GPU); `~/.kaggle/kaggle.json` in place; Kaggle Secret `HF_TOKEN` (write scope) added; private HF model repo created. Check: `uv tool run kaggle kernels list --mine` succeeds.
- [ ] **Step 2:** Pin the lerobot commit: latest `main` commit whose `docs/source/peft_training.mdx` contains `--peft.method_type`. Record in `docs/kaggle-notes.md`.
- [ ] **Step 3:** Smoke config `configs/smoke.toml`: 200 steps, `save_freq=100`. Launch `--mode smoke`, which runs: batch probe (32 → 16 → 8, 20 steps each, stop at first that fits), precision probe (fp16 AMP, fall back to fp32), the 200-step train, one `lerobot-eval` with `--eval.n_episodes=1`, then a second launch that must log resume from step 100 or 200.
- [ ] **Step 4:** Verify from `kaggle kernels output`: log shows chosen batch, precision, steps/sec, one eval episode completed (EGL works), and resume. Write steps/sec, batch and precision into `docs/kaggle-notes.md`.
- [ ] **Step 5:** Set the A/B/C step budget: `steps = floor(0.85 * 6h * 3600 * steps_per_sec)`, capped at 30 000. Record the formula and value in `docs/kaggle-notes.md`.
- [ ] **Step 6:** Commit `feat: kaggle runner, smoke-tested`.

### Task 3: Harness parity — reproduce a published checkpoint

**Files:**
- Create: `results/parity/`, `docs/parity.md`, `tests/fixtures/eval_info_sample.json`

- [ ] **Step 1:** Find the published SmolVLA LIBERO checkpoint on the Hub (start with `HuggingFaceVLA/smolvla_libero`; else `huggingface_hub.list_models(search="smolvla libero")`) and its reported LIBERO-Spatial success rate with source link. Record both in `docs/parity.md`.
- [ ] **Step 2:** `launch.py --mode eval --policy-path <that id>` with 10 episodes × 10 tasks, seed 0. Pull `eval_info.json` into `results/parity/`.
- [ ] **Step 3:** Copy a trimmed version (2 tasks, 2 episodes each) to `tests/fixtures/eval_info_sample.json` for Task 4.
- [ ] **Step 4:** Write the measured vs reported success into `docs/parity.md`. Parity = within the 95 % Wilson interval of the reported rate. If outside, list candidate causes (n_action_steps, image resolution, seed, version) before Task 5; do not proceed to compare runs on an unexplained harness.
- [ ] **Step 5:** Commit `exp: harness parity on published SmolVLA LIBERO checkpoint`.

### Task 4: Results aggregator

**Files:**
- Create: `src/vlaexp/results.py`, `scripts/summarize.py`, `tests/test_results.py`

**Interfaces:**
- Produces:
  - `wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]`
  - `parse_eval_info(path: Path) -> dict[str, list[bool]]` — task name → per-episode success, from the pinned lerobot's real format
  - `summarize(runs: dict[str, Path]) -> list[dict]` — per run: overall success, Wilson CI, per-task success
  - `scripts/summarize.py results/ --out results/summary.md` — markdown table (run, trainable params, steps, success %, 95 % CI) + per-task table

- [ ] **Step 1: Failing tests:**
  - `test_wilson_known_value`: `wilson(90, 100)` ≈ `(0.826, 0.945)` to 3 dp
  - `test_wilson_edges`: `wilson(0, 10)[0] == 0`, `wilson(10, 10)[1] == 1`
  - `test_parse_fixture`: fixture → 2 tasks × 2 episodes, booleans match the file
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `feat: eval aggregation with Wilson intervals`.

### Task 5: Runs A / B / C

**Files:**
- Create: `configs/a_default.toml` (`peft_r=None`, `lr=1e-4`, `scheduler_decay_lr=2.5e-6`), `configs/b_lora_r64.toml` (`peft_r=64, peft_alpha=64, lr=1e-3, scheduler_decay_lr=1e-4`), `configs/c_lora_r8.toml` (`peft_r=8, peft_alpha=8`, same lr as B); all in `group="abc"` with the Task 2 budget.

- [ ] **Step 1:** `check_group` passes on the three configs (run via a one-line `uv run python -c`).
- [ ] **Step 2:** Launch A, B, C (one Kaggle session each; resume if killed). Record GPU-hours used per run in `docs/kaggle-notes.md`. Abort and rethink if cumulative GPU-h would exceed 20 before evals.
- [ ] **Step 3:** From each run's log, record trainable-parameter count and final train loss into `results/<run>/meta.json`.
- [ ] **Step 4:** Eval each final checkpoint: 100 episodes, seed 0. Pull `eval_info.json` to `results/<run>/`.
- [ ] **Step 5:** `uv run python scripts/summarize.py results/` → `results/summary.md`. Commit `exp: default vs LoRA r64 vs LoRA r8`.

### Task 6: Eval-time ablation — action-chunk execution

- [ ] **Step 1:** On the best of A/B/C, eval with `n_action_steps` ∈ {1, 10, 50} (50 = default chunk), 100 episodes each, seed 0, into `results/chunk_<n>/`.
- [ ] **Step 2:** Re-run `summarize.py`; add wall-clock per episode from the eval logs as a column.
- [ ] **Step 3:** Commit `exp: action-chunk execution ablation`.

### Task 7: Writeup

**Files:**
- Create: `README.md`

- [ ] **Step 1:** README: question; setup (model, dataset, suite, hardware, precision, step budget and why); parity result vs published; main table A/B/C with CIs and trainable params; chunk ablation table; what the CIs do and do not let us claim (overlapping intervals = no claim); limitations (single training seed, short budget vs paper's 100k steps, T4 precision); exact reproduce commands; GPU-hours spent.
- [ ] **Step 2:** `uv run pytest -q` green; commit `docs: results and README`.
