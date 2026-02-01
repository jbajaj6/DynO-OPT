# DynO-OPT (Dynamic & Online Optimizer)

DynO-OPT is a **Gymnasium-compatible RL environment** where an agent repeatedly controls training *mid-run* (not one-shot hyperparameters). Each episode trains a small “child model” from scratch for a fixed compute budget **T optimizer steps**. Every window of **W steps**, the agent chooses:

- optimizer (SGD-momentum / AdamW / RMSprop)
- LR bucket, weight decay bucket, grad-clip bucket
- schedule mode (constant / warmup-within-window / decay-within-window)
- next window length (10/20/50)
- **step-size multiplier bucket** (scales the applied update **distinctly from LR**)

The repo includes:
- `dynoopt/`: Python package (env + tasks + reward + optimizer wrapper)
- `scripts/`: baseline training, PPO training, eval + plots
- `configs/`: YAML configs (env, PPO, tasks)
- `results/`: auto-generated logs + figures (gitignored except `.gitkeep`)
- `tests/`: minimal unit tests

## Install

Requires **Python 3.11 or higher**.

```bash
pip install -e ".[dev]"
```

Notes:
- `torch` + `torchvision` must be installed for your platform (GPU optional).
- FashionMNIST is downloaded to `data/fashionmnist/` on first use.

## Quickstart

### 1) Run a fixed baseline (logs + plots)

```bash
python scripts/run_baseline.py --task fashionmnist_cnn
```

This writes a run folder under `results/` containing:
- `log.jsonl` (one JSON record per window)
- `episode_replay.png` (val loss, optimizer timeline, LR/step_mult trace, clip_frac)
- `policy_fingerprint.png` (histograms over discrete action buckets)

### 2) Train an online controller (SB3 PPO)

```bash
python scripts/train_ppo.py --multitask --seed 0
```

This saves:
- `results/<run>/policy.zip`
- `results/<run>/train_windows.jsonl` (per-window logs from VecEnv rollout)

### 3) Evaluate online vs one-shot + ablations

```bash
python scripts/eval.py \
  --policy results/<ppo_run>/policy.zip \
  --ablations freeze_after_step0,remove_obs_history_slopes
```

Outputs:
- `results/<eval_run>/summary.csv`
- `results/<eval_run>/episode_logs/*.jsonl`

The key “online adaptation matters” comparisons are:
- `ppo_online` vs `ppo_one_shot` (open-loop: uses only initial observation + time fraction)
- `ppo_online` vs `ppo_online+freeze0` (repeats the first action forever)
- `ppo_online` vs `ppo_online+nohist` (removes slopes + short history)
- `ppo_online` vs `ppo_online+fixopt` / `+fixclip` (disables specific controls)

### 4) Make plots from the latest evaluation run

```bash
python scripts/plot_results.py
```

## Reproducing “paper-style” figures

1) Train PPO (multi-task or A+B only):
```bash
python scripts/train_ppo.py --train-tasks fashionmnist_cnn,synthetic_regression --seed 0
```

2) Evaluate on all tasks (including unseen C):
```bash
python scripts/eval.py --policy results/<ppo_run>/policy.zip --seeds 0,1,2
python scripts/plot_results.py
```

3) Optional: include the "best fixed schedule" baseline from a small offline grid search:
```bash
python scripts/eval.py --include-grid-best-fixed --seeds 0,1,2
```
**Note**: The grid search uses only the first seed to find the best action, then evaluates it across all seeds.

## Environment details (what’s implemented)

### Action space
Gymnasium `MultiDiscrete`:
`[a_opt, a_lr, a_wd, a_clip, a_sched, a_win, a_step]`

Buckets are defined in `configs/env_default.yaml`.

### Step-size multiplier semantics (distinct from LR)
Implemented in `dynoopt/optim_wrappers.py` as:
1) snapshot params `θ_old`
2) run `optimizer.step()` to get `θ_new_raw`
3) compute `u_raw = θ_old - θ_new_raw`
4) apply `θ <- θ_old - step_mult * u_raw`

This scales the **applied update** without “baking it into” the LR.

### Observation design
The environment emits a single flat `float32` vector with:
- scalars at window end (time fraction, log losses, generalization gap, metric)
- window trend stats (slopes, curvature, update ratio, grad norm stats, clipping, NaN/Inf flag)
- one-hots for the last applied action (all discrete buckets)
- short summary of the last 2 windows (to force online adaptation)

### Reward functions
All three reward types (A/B/C) are implemented in `dynoopt/rewards.py` and selected via config.

## Tests

```bash
pytest -q
```

Includes:
- Gymnasium API sanity
- determinism (same seed + fixed actions => identical val loss curve)
- action decoding correctness
- step_mult scaling correctness

