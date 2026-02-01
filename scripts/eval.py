from __future__ import annotations

import sys
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from stable_baselines3 import PPO

from dynoopt.analysis.metrics import compute_episode_metrics
from dynoopt.env import DynOOptEnv
from dynoopt.utils.config import deep_update, load_yaml, save_yaml
from dynoopt.utils.jsonl import JsonlWriter

from common import make_results_run_dir, make_run_id, save_run_configs


class Policy(Protocol):
    def reset(self, obs: np.ndarray) -> None: ...

    def act(self, obs: np.ndarray) -> np.ndarray: ...


@dataclass
class FixedPolicy:
    action: np.ndarray

    def reset(self, obs: np.ndarray) -> None:
        return None

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.action


class RandomPolicy:
    def __init__(self, action_space, seed: int) -> None:
        self.action_space = action_space
        self.rng = np.random.default_rng(seed)

    def reset(self, obs: np.ndarray) -> None:
        return None

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.action_space.sample()


class SB3Policy:
    def __init__(self, model: PPO, deterministic: bool = True) -> None:
        self.model = model
        self.deterministic = deterministic

    def reset(self, obs: np.ndarray) -> None:
        return None

    def act(self, obs: np.ndarray) -> np.ndarray:
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return np.asarray(action, dtype=np.int64)


class ObsMaskPolicy:
    def __init__(self, base: Policy, *, mask_slopes_and_history: bool) -> None:
        self.base = base
        self.mask = bool(mask_slopes_and_history)

    def reset(self, obs: np.ndarray) -> None:
        self.base.reset(self._mask(obs))

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.base.act(self._mask(obs))

    def _mask(self, obs: np.ndarray) -> np.ndarray:
        if not self.mask:
            return obs
        o = np.array(obs, dtype=np.float32, copy=True)
        # Zero B features (trend stats) and D (2-window summary).
        o[5:13] = 0.0
        o[-10:] = 0.0
        return o


class FreezeAfterStep0Policy:
    def __init__(self, base: Policy) -> None:
        self.base = base
        self._frozen: np.ndarray | None = None

    def reset(self, obs: np.ndarray) -> None:
        self.base.reset(obs)
        self._frozen = None

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self._frozen is None:
            self._frozen = np.asarray(self.base.act(obs), dtype=np.int64)
        return self._frozen


class OneShotOpenLoopPolicy:
    """Uses the initial observation (plus time fraction and last-action one-hots) only."""

    def __init__(self, base: Policy) -> None:
        self.base = base
        self._obs0: np.ndarray | None = None
        self._last_action: np.ndarray | None = None

        # Layout: [A(5), B(8), C(onehots 37), D(10)]
        self._onehot_start = 13
        self._onehot_end = 50

    def reset(self, obs: np.ndarray) -> None:
        self._obs0 = np.array(obs, dtype=np.float32, copy=True)
        self._last_action = None
        self.base.reset(self._obs0)

    def act(self, obs: np.ndarray) -> np.ndarray:
        assert self._obs0 is not None
        o = np.array(self._obs0, dtype=np.float32, copy=True)
        # Update t_frac from current obs.
        o[0] = float(obs[0])
        # Update last-action one-hots from previous chosen action (policy-internal state).
        if self._last_action is not None:
            o[self._onehot_start : self._onehot_end] = 0.0
            # Reconstruct one-hots by setting the exact bucket ids.
            # Action ids are: [opt, lr, wd, clip, sched, win, step] with sizes [3,9,6,6,3,3,7].
            offsets = [0, 3, 12, 18, 24, 27, 30]
            sizes = [3, 9, 6, 6, 3, 3, 7]
            for k, (off, sz) in enumerate(zip(offsets, sizes)):
                idx = int(self._last_action[k])
                if 0 <= idx < sz:
                    o[self._onehot_start + off + idx] = 1.0

        a = np.asarray(self.base.act(o), dtype=np.int64)
        self._last_action = a
        return a


class ActionClampPolicy:
    def __init__(self, base: Policy, *, fix_opt_id: int | None = None, fix_clip_id: int | None = None) -> None:
        self.base = base
        self.fix_opt_id = fix_opt_id
        self.fix_clip_id = fix_clip_id

    def reset(self, obs: np.ndarray) -> None:
        self.base.reset(obs)

    def act(self, obs: np.ndarray) -> np.ndarray:
        a = np.asarray(self.base.act(obs), dtype=np.int64).copy()
        if self.fix_opt_id is not None:
            a[0] = int(self.fix_opt_id)
        if self.fix_clip_id is not None:
            a[3] = int(self.fix_clip_id)
        return a


def _run_episode(
    *,
    env_cfg: dict[str, Any],
    task_id: str,
    seed: int,
    policy: Policy,
    method: str,
    out_dir: Path,
) -> dict[str, Any]:
    cfg = deep_update(env_cfg, {"task": {"id": task_id}, "seed": int(seed)})
    env = DynOOptEnv(cfg)
    obs, reset_info = env.reset(seed=int(seed))
    policy.reset(obs)

    log_path = out_dir / f"{method}__{task_id}__seed{seed}.jsonl"
    records: list[dict[str, Any]] = []
    with JsonlWriter(log_path) as w:
        step_idx = 0
        done = False
        while not done:
            action = policy.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            if step_idx == 0:
                info["init_val_loss"] = float(reset_info.get("init_val_loss", np.nan))
            info["method"] = method
            info["reward"] = float(reward)
            w.write(info)
            records.append(info)
            done = bool(terminated or truncated)
            step_idx += 1

    # Summary metrics.
    thr = cfg["reward"]["threshold_per_task"].get(task_id, None)
    metrics = compute_episode_metrics(records=records, init_val_loss=reset_info.get("init_val_loss", None), threshold=thr)
    return {
        "method": method,
        "task_id": task_id,
        "seed": seed,
        "final_val_loss": metrics.final_val_loss,
        "auc_val_loss": metrics.auc_val_loss,
        "time_to_threshold": metrics.time_to_threshold,
        "diverged": metrics.diverged,
        "log_path": str(log_path),
    }


def _simulate_final_val_loss(*, env_cfg: dict[str, Any], task_id: str, seed: int, action: np.ndarray) -> float:
    cfg = deep_update(env_cfg, {"task": {"id": task_id}, "seed": int(seed)})
    env = DynOOptEnv(cfg)
    obs, reset_info = env.reset(seed=int(seed))
    done = False
    last_val = float(reset_info.get("init_val_loss", np.inf))
    while not done:
        obs, reward, terminated, truncated, info = env.step(action)
        last_val = float(info.get("val_loss_end", last_val))
        done = bool(terminated or truncated)
    return last_val


def _candidate_actions_for_task(task_id: str, env_cfg: dict[str, Any]) -> list[np.ndarray]:
    d = env_cfg["baseline_defaults"]
    # Keep window_len=20 and step_mult=1.0 by default for tuning.
    win_id = int(d["win_id"])
    step_id = int(d["step_id"])
    sched_ids = [0, 2]  # constant, decay

    if task_id == "fashionmnist_cnn":
        opt_ids = [1]  # AdamW
        lr_ids = [3, 4, 5]  # 3e-4, 1e-3, 3e-3
        wd_ids = [0, 3]  # 0, 1e-4
        clip_ids = [0, 3]  # off, 1.0
    elif task_id == "synthetic_regression":
        opt_ids = [0, 1]  # SGD, AdamW
        lr_ids = [4, 5, 6]  # 1e-3, 3e-3, 1e-2
        wd_ids = [0, 2]  # 0, 1e-5
        clip_ids = [0, 3]  # off, 1.0
        sched_ids = [0]  # constant
    else:  # tiny_char_lm
        opt_ids = [1]  # AdamW
        lr_ids = [2, 3, 4]  # 1e-4, 3e-4, 1e-3
        wd_ids = [0]  # 0
        clip_ids = [3]  # 1.0
        sched_ids = [0, 2]  # constant, decay

    cands: list[np.ndarray] = []
    for opt_id in opt_ids:
        for lr_id in lr_ids:
            for wd_id in wd_ids:
                for clip_id in clip_ids:
                    for sched_id in sched_ids:
                        cands.append(
                            np.asarray([opt_id, lr_id, wd_id, clip_id, sched_id, win_id, step_id], dtype=np.int64)
                        )
    return cands


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env-config", type=str, default="configs/env_default.yaml")
    p.add_argument("--policy", type=str, default=None, help="Path to SB3 PPO .zip")
    p.add_argument("--tasks", type=str, default="fashionmnist_cnn,synthetic_regression,tiny_char_lm")
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--include-grid-best-fixed", action="store_true", help="Baseline A: offline small grid-search.")
    p.add_argument("--ablations", type=str, default="", help="Comma-separated ablations.")
    args = p.parse_args()

    env_cfg = load_yaml(args.env_config)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    abls = {a.strip() for a in args.ablations.split(",") if a.strip()}

    run_id = make_run_id("eval")
    run_dir = make_results_run_dir(run_id)
    logs_dir = run_dir / "episode_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    save_run_configs(run_dir, env_cfg=env_cfg)
    save_yaml({"tasks": tasks, "seeds": seeds, "ablations": sorted(abls), "policy": args.policy}, run_dir / "eval_args.yaml")

    methods: list[tuple[str, Policy]] = []

    # Random baseline.
    dummy_env = DynOOptEnv(env_cfg)
    methods.append(("random", RandomPolicy(dummy_env.action_space, seed=0)))

    # Fixed schedule baseline (baseline_defaults).
    d = env_cfg["baseline_defaults"]
    fixed_action = np.asarray([d["opt_id"], d["lr_id"], d["wd_id"], d["clip_id"], d["sched_id"], d["win_id"], d["step_id"]], dtype=np.int64)
    methods.append(("fixed", FixedPolicy(fixed_action)))

    if args.include_grid_best_fixed:
        best_actions: dict[str, list[int]] = {}
        best_scores: dict[str, float] = {}
        for task_id in tasks:
            best_loss = float("inf")
            best_a: np.ndarray | None = None
            for cand in _candidate_actions_for_task(task_id, env_cfg):
                loss = _simulate_final_val_loss(env_cfg=env_cfg, task_id=task_id, seed=seeds[0], action=cand)
                if loss < best_loss:
                    best_loss = float(loss)
                    best_a = cand
            if best_a is None:
                continue
            best_actions[task_id] = [int(x) for x in best_a.tolist()]
            best_scores[task_id] = float(best_loss)
        save_yaml({"best_actions": best_actions, "best_scores_seed0": best_scores}, run_dir / "grid_best_fixed.yaml")
        # Add per-task fixed policies.
        for task_id in tasks:
            if task_id in best_actions:
                methods.append((f"grid_best_fixed({task_id})", FixedPolicy(np.asarray(best_actions[task_id], dtype=np.int64))))

    base_sb3: Policy | None = None
    if args.policy is not None:
        model = PPO.load(args.policy, device="cpu")
        base_sb3 = SB3Policy(model, deterministic=True)
        methods.append(("ppo_online", base_sb3))
        methods.append(("ppo_one_shot", OneShotOpenLoopPolicy(base_sb3)))

    # Apply ablations to PPO online if requested.
    if base_sb3 is not None and abls:
        p_ab: Policy = base_sb3
        name = "ppo_online"
        if "remove_obs_history_slopes" in abls:
            p_ab = ObsMaskPolicy(p_ab, mask_slopes_and_history=True)
            name += "+nohist"
        if "freeze_after_step0" in abls:
            p_ab = FreezeAfterStep0Policy(p_ab)
            name += "+freeze0"
        if "disable_opt_switch" in abls:
            p_ab = ActionClampPolicy(p_ab, fix_opt_id=int(d["opt_id"]))
            name += "+fixopt"
        if "disable_clip_control" in abls:
            p_ab = ActionClampPolicy(p_ab, fix_clip_id=int(d["clip_id"]))
            name += "+fixclip"
        methods.append((f"{name}", p_ab))

    rows: list[dict[str, Any]] = []
    for method, pol in methods:
        for task_id in tasks:
            if method.startswith("grid_best_fixed(") and not method.endswith(f"({task_id})"):
                continue
            for seed in seeds:
                rows.append(_run_episode(env_cfg=env_cfg, task_id=task_id, seed=seed, policy=pol, method=method, out_dir=logs_dir))

    # Write summary table.
    out_csv = run_dir / "summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "task_id", "seed", "final_val_loss", "auc_val_loss", "time_to_threshold", "diverged", "log_path"],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(str(run_dir))


if __name__ == "__main__":
    main()
