# Kaggle notes

## One-time setup (needs the account owner)

1. kaggle.com → Settings → **Phone verification** (GPU kernels need it).
2. kaggle.com → Settings → API → **Create New Token** → save as `~/.kaggle/kaggle.json`, then `chmod 600 ~/.kaggle/kaggle.json`.
3. huggingface.co → Settings → Access Tokens → new token with **write** scope.
   kaggle.com → (any notebook) Add-ons → Secrets → add it as `HF_TOKEN`, and attach the secret to the
   kernels this repo pushes (first push: open the kernel once in the browser and tick the secret).
4. Check: `uvx kaggle kernels list --mine` prints without error.

## Pins

- LeRobot `51d8341111b07a7a57e5b27efd8bdea993aa50dd` (main on 2026-12-02; `docs/source/peft_training.mdx` documents `--peft.method_type`).
- LeRobot requires Python ≥ 3.12, so the kernel installs it into a uv-managed 3.12 venv at `/kaggle/tmp/venv`
  instead of Kaggle's system Python.
- Hub repos: policies `akshitgupta9162/smolvla-<run>`; checkpoint mirrors `akshitgupta9162/smolvla-<run>-ckpt-<config hash>` (private), so an edited config never resumes an old checkpoint.
- Kernels request `machine_shape: NvidiaTeslaT4`, install torch with `--torch-backend=auto`, and abort if CUDA is unavailable.
- Checkpoints live in `/kaggle/tmp/outputs/` (more room than `/kaggle/working`); after each mirror push only the newest step directory is kept.

## Smoke test (Task 2)

```bash
uv run python scripts/launch.py --config configs/smoke.toml --mode smoke
uvx kaggle kernels status <user>/smolvla-smoke-smoke
uvx kaggle kernels output <user>/smolvla-smoke-smoke -p build/out-smoke
grep -E "PROBE|THROUGHPUT|resuming|SMOKE OK" build/out-smoke/log.txt
```

Fill in after the run:

| Field | Value |
|---|---|
| batch size chosen | |
| AMP (fp16) works on T4 | |
| steps/sec | |
| resume picked up step-100 checkpoint | |
| EGL eval episode ran | |

## Step budget for A/B/C

`steps = floor(0.85 * 6 h * 3600 * steps_per_sec)`, capped at 30 000. Value: _pending smoke test_.

## GPU-hours used

| Run | GPU-h |
|---|---|
