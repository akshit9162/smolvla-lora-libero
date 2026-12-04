# Harness parity (Task 3)

Before comparing our own runs, check that our eval harness reproduces a published number.

## Published reference

SmolVLA paper (Shukor et al., arXiv 2506.01844v1), **Table 2** "Simulation benchmarks (LIBERO and Meta-World)":

| Model | Spatial | Object | Goal | Long | Avg |
|---|---|---|---|---|---|
| SmolVLA (0.45B) | **90** | 96 | 92 | 71 | 87.3 |

Protocol stated in the paper:
- 10 trials per task, 10 tasks per suite, binary success (§4.1).
- Multi-task training on all 1,693 LIBERO episodes, 100,000 steps, batch 64, action expert only, VLM frozen (§4.3).
- Action chunks of n = 50, but **in simulation a new chunk is predicted after every executed action** (§4.3).
  In LeRobot terms that is `--policy.n_action_steps=1`, not the default 50.
- 10 flow-matching steps at inference. Seeds not reported.

## Checkpoint under test

`lerobot/smolvla_libero` (official, most-downloaded SmolVLA LIBERO checkpoint on the Hub).
Its model card does not report success rates, so the paper's 90 % is the reference.

## Command

```bash
uv run python scripts/launch.py --config configs/smoke.toml --mode eval \
  --policy-path lerobot/smolvla_libero --n-action-steps 1
```

(eval mode only uses the config for the LeRobot pin; 10 episodes × 10 tasks, seed 0.)

## Result

| | Success (Spatial) | 95 % Wilson CI | n |
|---|---|---|---|
| Paper | 90 % | – | 100 |
| Ours | 77 % | 67.8–84.2 | 100 |

Run on HF Jobs (L4) by `scripts/pipeline.py`, stage `parity`, with `--rename_map` image→camera1, image2→camera2
(LeRobot `benchmarks/benchmarks.yaml`). The interval excludes 90 %: the harness does not reproduce the paper.
Task 5 scores 0/10; the other nine average 86 %. See the README §1 for candidate causes.

Parity = the paper's 90 % lies inside our interval. If it does not, check in order:
`n_action_steps`, image resolution / camera keys, eval seed, LeRobot version, dataset revision.
Do not start Task 5 comparisons on an unexplained gap.
