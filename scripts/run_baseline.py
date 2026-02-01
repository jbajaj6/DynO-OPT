from __future__ import annotations

import sys
import argparse
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from dynoopt.analysis.plots import plot_episode_replay, plot_policy_fingerprint
from dynoopt.env import DynOOptEnv
from dynoopt.utils.config import deep_update
from dynoopt.utils.jsonl import JsonlWriter

from common import make_results_run_dir, make_run_id, load_env_config, save_run_configs


def _baseline_action(env_cfg: dict[str, Any]) -> list[int]:
    d = env_cfg["baseline_defaults"]
    return [d["opt_id"], d["lr_id"], d["wd_id"], d["clip_id"], d["sched_id"], d["win_id"], d["step_id"]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env-config", type=str, default="configs/env_default.yaml")
    p.add_argument("--task", type=str, default=None, help="Override task id")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline", type=str, default="fixed", choices=["fixed", "random"])
    args = p.parse_args()

    env_cfg = load_env_config(args.env_config)
    env_cfg = deep_update(env_cfg, {"seed": int(args.seed)})
    if args.task is not None:
        env_cfg = deep_update(env_cfg, {"task": {"id": str(args.task)}})

    run_id = make_run_id(f"baseline_{env_cfg['task']['id']}_{args.baseline}_seed{args.seed}")
    run_dir = make_results_run_dir(run_id)
    save_run_configs(run_dir, env_cfg=env_cfg)

    env = DynOOptEnv(env_cfg)
    obs, reset_info = env.reset(seed=int(args.seed))

    action_fixed = _baseline_action(env_cfg)

    records: list[dict[str, Any]] = []
    log_path = run_dir / "log.jsonl"
    with JsonlWriter(log_path) as w:
        done = False
        step_idx = 0
        while not done:
            if args.baseline == "fixed":
                action = action_fixed
            elif args.baseline == "random":
                action = env.action_space.sample()
            else:
                raise ValueError(args.baseline)

            obs, reward, terminated, truncated, info = env.step(action)
            if step_idx == 0:
                info["init_val_loss"] = float(reset_info.get("init_val_loss", np.nan))
                info["init_train_loss"] = float(reset_info.get("init_train_loss", np.nan))
            info["method"] = args.baseline
            info["reward"] = float(reward)
            w.write(info)
            records.append(info)
            done = bool(terminated or truncated)
            step_idx += 1

    plot_episode_replay(records, out_path=run_dir / "episode_replay.png", title=run_id)
    plot_policy_fingerprint(records, out_path=run_dir / "policy_fingerprint.png", title=run_id)

    print(str(run_dir))


if __name__ == "__main__":
    main()
