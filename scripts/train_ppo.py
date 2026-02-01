from __future__ import annotations

import sys
import argparse
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from dynoopt.env import DynOOptEnv
from dynoopt.sb3.callbacks import EntCoefLinearScheduleCallback, JsonlStepLoggerCallback
from dynoopt.utils.config import deep_update, load_yaml
from dynoopt.utils.seeding import seed_everything

from common import make_results_run_dir, make_run_id, save_run_configs


def _make_env_fn(env_cfg: dict[str, Any], *, seed: int) -> Callable[[], DynOOptEnv]:
    def _init() -> DynOOptEnv:
        cfg = deep_update(env_cfg, {"seed": int(seed)})
        return DynOOptEnv(cfg)

    return _init


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env-config", type=str, default="configs/env_default.yaml")
    p.add_argument("--ppo-config", type=str, default="configs/ppo_default.yaml")
    p.add_argument("--multitask", action="store_true")
    p.add_argument("--train-tasks", type=str, default=None, help="Comma-separated task ids for multitask training.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    env_cfg = load_yaml(args.env_config)
    ppo_top = load_yaml(args.ppo_config)
    ppo_cfg = ppo_top["ppo"]
    vec_cfg = ppo_top["vecenv"]

    seed_everything(int(args.seed), deterministic_torch=bool(env_cfg.get("deterministic_torch", True)))

    if args.multitask or args.train_tasks:
        env_cfg = deep_update(env_cfg, {"task": {"id": "multitask"}})
    if args.train_tasks:
        ids = [s.strip() for s in args.train_tasks.split(",") if s.strip()]
        env_cfg = deep_update(env_cfg, {"task": {"multitask_ids": ids}})

    run_id = make_run_id(f"ppo_seed{args.seed}")
    run_dir = make_results_run_dir(run_id)
    save_run_configs(run_dir, env_cfg=env_cfg, ppo_cfg=ppo_top)

    n_envs = int(vec_cfg.get("n_envs", 1))
    kind = str(vec_cfg.get("kind", "dummy"))
    env_fns = [_make_env_fn(env_cfg, seed=int(args.seed) + i) for i in range(n_envs)]
    if kind == "subproc":
        vec_env = SubprocVecEnv(env_fns)
    else:
        vec_env = DummyVecEnv(env_fns)

    model = PPO(
        policy=str(ppo_cfg["policy"]),
        env=vec_env,
        learning_rate=float(ppo_cfg["learning_rate"]),
        gamma=float(ppo_cfg["gamma"]),
        gae_lambda=float(ppo_cfg["gae_lambda"]),
        clip_range=float(ppo_cfg["clip_range"]),
        ent_coef=float(ppo_cfg["ent_coef_start"]),
        vf_coef=float(ppo_cfg["vf_coef"]),
        max_grad_norm=float(ppo_cfg["max_grad_norm"]),
        n_steps=int(ppo_cfg["n_steps"]),
        batch_size=int(ppo_cfg["batch_size"]),
        n_epochs=int(ppo_cfg["n_epochs"]),
        seed=int(args.seed),
        verbose=1,
    )

    cb_ent = EntCoefLinearScheduleCallback(
        ent_coef_start=float(ppo_cfg["ent_coef_start"]),
        ent_coef_end=float(ppo_cfg["ent_coef_end"]),
    )
    cb_jsonl = JsonlStepLoggerCallback(run_dir / "train_windows.jsonl")

    model.learn(total_timesteps=int(ppo_cfg["total_timesteps"]), callback=[cb_ent, cb_jsonl], progress_bar=True)

    model_path = run_dir / "policy.zip"
    model.save(model_path)

    print(str(run_dir))


if __name__ == "__main__":
    main()
