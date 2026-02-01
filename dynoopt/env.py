from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from dynoopt.action import ActionBuckets, ActionDecoded, decode_action, one_hot
from dynoopt.optim_wrappers import StepMultiplierWrapper, StepResult, total_grad_norm, total_param_norm
from dynoopt.rewards import RewardConfig, RewardState, compute_reward
from dynoopt.schedules import lr_at_step
from dynoopt.stats import WindowSummary, clip, least_squares_slope, safe_log
from dynoopt.tasks.registry import TASK_IDS, load_task_specs, make_task_episode
from dynoopt.tasks.task_base import TaskBatch, TaskEpisode
from dynoopt.utils.config import deep_update
from dynoopt.utils.seeding import seed_everything


@dataclass(frozen=True)
class ObsSpec:
    n_opt: int = 3
    n_lr: int = 9
    n_wd: int = 6
    n_clip: int = 6
    n_sched: int = 3
    n_win: int = 3
    n_step: int = 7

    @property
    def dim(self) -> int:
        base = 13
        onehots = self.n_opt + self.n_lr + self.n_wd + self.n_clip + self.n_sched + self.n_win + self.n_step
        hist = 10
        return base + onehots + hist


def _select_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def _to_action_buckets(cfg: dict[str, Any]) -> ActionBuckets:
    b = cfg["action_buckets"]
    return ActionBuckets(
        optimizers=list(b["optimizers"]),
        lr=[float(x) for x in b["lr"]],
        weight_decay=[float(x) for x in b["weight_decay"]],
        grad_clip=[float(x) for x in b["grad_clip"]],
        schedule_mode=list(b["schedule_mode"]),
        window_len=[int(x) for x in b["window_len"]],
        step_mult=[float(x) for x in b["step_mult"]],
    )


def _make_optimizer(
    *,
    opt_name: str,
    params: list[torch.nn.Parameter],
    lr: float,
    weight_decay: float,
    optim_params: dict[str, Any],
) -> torch.optim.Optimizer:
    if opt_name == "sgd_momentum":
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=float(optim_params["sgd_momentum"]),
            nesterov=bool(optim_params["sgd_nesterov"]),
            weight_decay=weight_decay,
        )
    if opt_name == "adamw":
        b1, b2 = optim_params["adam_betas"]
        return torch.optim.AdamW(
            params,
            lr=lr,
            betas=(float(b1), float(b2)),
            eps=float(optim_params["adam_eps"]),
            weight_decay=weight_decay,
        )
    if opt_name == "rmsprop":
        return torch.optim.RMSprop(
            params,
            lr=lr,
            alpha=float(optim_params["rmsprop_alpha"]),
            momentum=float(optim_params["rmsprop_momentum"]),
            eps=float(optim_params["rmsprop_eps"]),
            weight_decay=weight_decay,
        )
    raise ValueError(f"Unknown optimizer: {opt_name}")


def _is_finite_model(model: torch.nn.Module) -> bool:
    for p in model.parameters():
        if not torch.isfinite(p).all().item():
            return False
    return True


def _is_finite_grads(params: list[torch.nn.Parameter]) -> bool:
    for p in params:
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all().item():
            return False
    return True


class DynOOptEnv(gym.Env[np.ndarray, np.ndarray]):
    """Gymnasium environment for dynamic & online optimizer control."""

    metadata = {"render_modes": []}

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = config
        self.obs_spec = ObsSpec()

        self.buckets = _to_action_buckets(config)
        self.action_space = spaces.MultiDiscrete(self.buckets.nvec)
        self.observation_space = spaces.Box(
            low=-20.0,
            high=20.0,
            shape=(self.obs_spec.dim,),
            dtype=np.float32,
        )

        self._task_specs = load_task_specs()

        self._device = _select_device(str(config.get("device", "auto")))
        self._deterministic_torch = bool(config.get("deterministic_torch", True))

        # Runtime state
        self._task_id: str | None = None
        self._task: TaskEpisode | None = None
        self._model: torch.nn.Module | None = None
        self._params: list[torch.nn.Parameter] = []

        self._optimizer: torch.optim.Optimizer | None = None
        self._opt_wrapper: StepMultiplierWrapper | None = None
        self._current_opt_name: str | None = None

        self._t = 0
        self._T = 0
        self._k_val = int(config["budget"]["k_val"])
        self._m_val_batches = int(config["budget"]["m_val_batches"])
        self._m_val_batches_w = int(config["budget"].get("m_val_batches_within_window", 1))

        self._last_action: ActionDecoded | None = None
        self._history: deque[WindowSummary] = deque(maxlen=2)

        self._reward_cfg: RewardConfig | None = None
        self._reward_state: RewardState | None = None

        self._np_random = None
        self._seed = int(config.get("seed", 0))
        self._episode_seed: int = self._seed

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        seed = self._seed if seed is None else int(seed)
        self._episode_seed = seed
        self._np_random, _ = gym.utils.seeding.np_random(seed)
        seed_everything(seed, deterministic_torch=self._deterministic_torch)

        task_cfg = self.cfg["task"]
        task_id = str(task_cfg["id"])
        if task_id == "multitask":
            choices = list(task_cfg.get("multitask_ids", TASK_IDS))
            task_id = str(self._np_random.choice(choices))
        if task_id not in TASK_IDS:
            raise ValueError(f"Unknown task id: {task_id}. Expected one of {TASK_IDS} or multitask.")

        overrides = dict(task_cfg.get("overrides", {}) or {})
        per_task = dict(task_cfg.get("overrides_per_task", {}) or {})
        if task_id in per_task:
            overrides = deep_update(overrides, per_task[task_id])

        self._task_id = task_id
        self._task = make_task_episode(
            task_id,
            seed=seed,
            device=self._device,
            m_val_batches=self._m_val_batches,
            m_val_batches_within_window=self._m_val_batches_w,
            task_specs=self._task_specs,
            task_overrides=overrides,
        )

        init_scale = float(task_cfg.get("init_scale", 1.0))
        if init_scale != 1.0:
            with torch.no_grad():
                for p in self._task.model.parameters():
                    p.mul_(init_scale)

        self._model = self._task.model
        self._params = [p for p in self._model.parameters() if p.requires_grad]

        self._t = 0
        self._T = int(self._task.T)
        self._history.clear()

        self._optimizer = None
        self._opt_wrapper = None
        self._current_opt_name = None

        # Default "last action" (used for one-hots at t=0).
        dflt = self.cfg["baseline_defaults"]
        self._last_action = decode_action(
            [dflt["opt_id"], dflt["lr_id"], dflt["wd_id"], dflt["clip_id"], dflt["sched_id"], dflt["win_id"], dflt["step_id"]],
            self.buckets,
        )

        init_val_loss, init_val_metric = self._evaluate(self._task.val_batches())
        init_train_loss = self._evaluate_train_probe()

        thr_map = dict(self.cfg["reward"]["threshold_per_task"])
        threshold = float(thr_map.get(task_id, float("inf")))
        self._reward_cfg = RewardConfig(
            kind=str(self.cfg["reward"]["kind"]),
            divergence_penalty_A=float(self.cfg["reward"]["divergence_penalty_A"]),
            divergence_penalty_B=float(self.cfg["reward"]["divergence_penalty_B"]),
            divergence_penalty_C=float(self.cfg["reward"]["divergence_penalty_C"]),
            clip_lo=float(self.cfg["reward"]["clip_reward"][0]),
            clip_hi=float(self.cfg["reward"]["clip_reward"][1]),
            stability_penalty_clip_frac=float(self.cfg["reward"]["stability_penalty_clip_frac"]),
            stability_penalty_grad_var=float(self.cfg["reward"]["stability_penalty_grad_var"]),
            threshold=threshold,
        )
        self._reward_state = RewardState(prev_val_loss=float(init_val_loss), init_val_loss=float(init_val_loss))

        obs = self._build_obs(
            t=self._t,
            T=self._T,
            train_loss_end=float(init_train_loss),
            val_loss_end=float(init_val_loss),
            val_metric=float(init_val_metric),
            train_log_losses=[],
            val_log_losses=[],
            val_log_x=[],
            update_ratio_logs=[],
            grad_norm_logs=[],
            grad_norms_raw=[],
            clip_applied=0,
            W_executed=0,
            nan_inf_flag=0.0,
        )

        info = {
            "task_id": task_id,
            "seed": seed,
            "t": self._t,
            "T": self._T,
            "init_train_loss": float(init_train_loss),
            "init_val_loss": float(init_val_loss),
            "init_val_metric": float(init_val_metric),
        }
        return obs, info

    def _evaluate_train_probe(self) -> float:
        assert self._task is not None
        assert self._model is not None
        self._model.eval()
        with torch.no_grad():
            b = self._task.next_train_batch()
            loss = self._task.loss(self._model, b).item()
        return float(loss)

    def _evaluate(self, batches: list[TaskBatch]) -> tuple[float, float]:
        assert self._task is not None
        assert self._model is not None
        self._model.eval()
        total_loss = 0.0
        total_metric = 0.0
        with torch.no_grad():
            for b in batches:
                total_loss += float(self._task.loss(self._model, b).item())
                total_metric += float(self._task.metric(self._model, b))
        n = max(len(batches), 1)
        return total_loss / n, total_metric / n

    def step(self, action: np.ndarray):
        if self._task is None or self._model is None:
            raise RuntimeError("Call reset() before step().")

        a = decode_action(action, self.buckets)
        self._last_action = a

        remaining = self._T - self._t
        if remaining <= 0:
            obs = self._build_obs(
                t=self._t,
                T=self._T,
                train_loss_end=float("inf"),
                val_loss_end=float("inf"),
                val_metric=0.0,
                train_log_losses=[],
                val_log_losses=[],
                val_log_x=[],
                update_ratio_logs=[],
                grad_norm_logs=[],
                grad_norms_raw=[],
                clip_applied=0,
                W_executed=0,
                nan_inf_flag=0.0,
            )
            return obs, 0.0, True, False, {"task_id": self._task_id, "t": self._t, "T": self._T}

        W_target = int(a.window_len)
        W = min(W_target, remaining)

        optim_params = dict(self.cfg.get("optim_params", {}))

        switched = False
        if (self._optimizer is None) or (self._current_opt_name != a.opt_name):
            self._optimizer = _make_optimizer(
                opt_name=a.opt_name,
                params=self._params,
                lr=float(a.lr),
                weight_decay=float(a.weight_decay),
                optim_params=optim_params,
            )
            self._opt_wrapper = StepMultiplierWrapper(self._optimizer, self._model)
            switched = self._current_opt_name is not None
            self._current_opt_name = a.opt_name

        assert self._optimizer is not None
        assert self._opt_wrapper is not None

        # Ensure deterministic buffer behavior on optimizer switches.
        if switched:
            self._optimizer.state.clear()

        # Update constant params each window.
        for g in self._optimizer.param_groups:
            g["weight_decay"] = float(a.weight_decay)

        train_log_losses: list[float] = []
        val_log_losses: list[float] = []
        val_log_x: list[float] = []
        update_ratio_logs: list[float] = []
        grad_norm_logs: list[float] = []
        grad_norms_raw: list[float] = []
        clip_applied = 0
        nan_inf_flag = 0.0
        diverged = False
        train_loss_end_raw: float | None = None

        for i in range(W):
            lr_i = lr_at_step(base_lr=float(a.lr), mode=a.schedule_mode, i=i, W=W)
            for g in self._optimizer.param_groups:
                g["lr"] = float(lr_i)

            self._optimizer.zero_grad(set_to_none=True)
            self._model.train()

            batch = self._task.next_train_batch()
            loss_t = self._task.loss(self._model, batch)
            if not torch.isfinite(loss_t).all().item():
                diverged = True
                nan_inf_flag = 1.0
                break

            loss_t.backward()

            if not _is_finite_grads(self._params):
                diverged = True
                nan_inf_flag = 1.0
                break

            grad_norm = total_grad_norm(self._params)
            grad_norms_raw.append(float(grad_norm))
            grad_norm_logs.append(safe_log(float(grad_norm)))

            if a.grad_clip > 0.0:
                total_norm = torch.nn.utils.clip_grad_norm_(self._params, max_norm=float(a.grad_clip))
                if float(total_norm) > float(a.grad_clip):
                    clip_applied += 1

            step_res: StepResult = self._opt_wrapper.step(step_mult=float(a.step_mult))

            ratio = float(step_res.applied_update_norm) / (float(step_res.param_norm_before) + 1e-12)
            update_ratio_logs.append(safe_log(ratio))

            train_log_losses.append(safe_log(float(loss_t.detach().item())))
            train_loss_end_raw = float(loss_t.detach().item())

            self._t += 1

            if not _is_finite_model(self._model):
                diverged = True
                nan_inf_flag = 1.0
                break

            if (self._k_val > 0) and ((i + 1) % self._k_val == 0):
                v_loss, _ = self._evaluate(self._task.val_batches_within_window())
                val_log_losses.append(safe_log(float(v_loss)))
                val_log_x.append(float(i + 1))

            if self._t >= self._T:
                break

        W_executed = len(train_log_losses)

        # Full proxy validation at window end (unless diverged with non-finite params).
        if diverged:
            val_loss_end, val_metric = float("inf"), 0.0
        else:
            val_loss_end, val_metric = self._evaluate(self._task.val_batches())

        train_loss_end = float(train_loss_end_raw) if train_loss_end_raw is not None else float("inf")

        if W_executed >= 2:
            x = [float(j) for j in range(W_executed)]
            train_slope = least_squares_slope(x, train_log_losses) * float(W_executed)
        else:
            train_slope = 0.0
        train_slope = clip(train_slope, -2.0, 2.0)

        if len(val_log_losses) >= 2:
            # val_log_x contains actual step indices within window [k_val, 2*k_val, ...].
            # Compute slope (change per step), then scale by the actual span of validation evaluations.
            val_span = val_log_x[-1] - val_log_x[0] if len(val_log_x) >= 2 else float(W_executed)
            val_slope = least_squares_slope(val_log_x, val_log_losses) * float(val_span)
        else:
            val_slope = 0.0
        val_slope = clip(val_slope, -2.0, 2.0)

        if W_executed >= 3:
            start = train_log_losses[0]
            mid = train_log_losses[W_executed // 2]
            end = train_log_losses[-1]
            curvature = clip(float(end - 2.0 * mid + start), -20.0, 20.0)
        else:
            curvature = 0.0

        update_ratio_mean = float(np.mean(update_ratio_logs)) if update_ratio_logs else 0.0
        grad_norm_mean = float(np.mean(grad_norm_logs)) if grad_norm_logs else 0.0
        grad_var = float(np.var(np.asarray(grad_norms_raw, dtype=np.float64))) if len(grad_norms_raw) >= 2 else 0.0
        grad_norm_log_var = safe_log(grad_var + 1e-12)
        clip_frac = float(clip_applied) / float(W_executed) if W_executed > 0 else 0.0

        self._history.appendleft(
            WindowSummary(
                train_loss_slope=float(train_slope),
                val_loss_slope=float(val_slope),
                update_ratio_mean=float(update_ratio_mean),
                grad_norm_mean=float(grad_norm_mean),
                clip_frac=float(clip_frac),
            )
        )

        terminated = bool(diverged or (self._t >= self._T))
        truncated = False

        assert self._reward_cfg is not None
        assert self._reward_state is not None
        reward = compute_reward(
            cfg=self._reward_cfg,
            state=self._reward_state,
            val_loss_new=float(val_loss_end),
            W=max(int(W_executed), 1),
            clip_frac=float(clip_frac),
            grad_norm_log_var=float(grad_norm_log_var),
            terminated=terminated,
            diverged=diverged,
        )

        obs = self._build_obs(
            t=self._t,
            T=self._T,
            train_loss_end=float(train_loss_end),
            val_loss_end=float(val_loss_end),
            val_metric=float(val_metric),
            train_log_losses=train_log_losses,
            val_log_losses=val_log_losses,
            val_log_x=val_log_x,
            update_ratio_logs=update_ratio_logs,
            grad_norm_logs=grad_norm_logs,
            grad_norms_raw=grad_norms_raw,
            clip_applied=clip_applied,
            W_executed=W_executed,
            nan_inf_flag=float(nan_inf_flag),
            train_slope=float(train_slope),
            val_slope=float(val_slope),
            curvature=float(curvature),
            update_ratio_mean=float(update_ratio_mean),
            grad_norm_mean=float(grad_norm_mean),
            grad_norm_log_var=float(grad_norm_log_var),
            clip_frac=float(clip_frac),
        )

        info = {
            "task_id": self._task_id,
            "seed": self._episode_seed,
            "t": self._t,
            "T": self._T,
            "W": int(W_executed),
            "action_ids": {
                "opt_id": a.opt_id,
                "lr_id": a.lr_id,
                "wd_id": a.wd_id,
                "clip_id": a.clip_id,
                "sched_id": a.sched_id,
                "win_id": a.win_id,
                "step_id": a.step_id,
            },
            "action_decoded": {
                "opt_name": a.opt_name,
                "lr": float(a.lr),
                "weight_decay": float(a.weight_decay),
                "grad_clip": float(a.grad_clip),
                "schedule_mode": a.schedule_mode,
                "window_len": int(a.window_len),
                "step_mult": float(a.step_mult),
            },
            "optimizer_switched": bool(switched),
            "train_loss_end": float(train_loss_end),
            "val_loss_end": float(val_loss_end),
            "val_metric": float(val_metric),
            "train_loss_slope": float(train_slope),
            "val_loss_slope": float(val_slope),
            "train_loss_curvature": float(curvature),
            "update_ratio_mean": float(update_ratio_mean),
            "grad_norm_mean": float(grad_norm_mean),
            "grad_norm_log_var": float(grad_norm_log_var),
            "clip_frac": float(clip_frac),
            "nan_inf_flag": float(nan_inf_flag),
            "reward": float(reward),
            "reward_kind": str(self._reward_cfg.kind),
            "diverged": bool(diverged),
        }

        return obs, float(reward), terminated, truncated, info

    def _build_obs(
        self,
        *,
        t: int,
        T: int,
        train_loss_end: float,
        val_loss_end: float,
        val_metric: float,
        train_log_losses: list[float],
        val_log_losses: list[float],
        val_log_x: list[float],
        update_ratio_logs: list[float],
        grad_norm_logs: list[float],
        grad_norms_raw: list[float],
        clip_applied: int,
        W_executed: int,
        nan_inf_flag: float,
        train_slope: float | None = None,
        val_slope: float | None = None,
        curvature: float | None = None,
        update_ratio_mean: float | None = None,
        grad_norm_mean: float | None = None,
        grad_norm_log_var: float | None = None,
        clip_frac: float | None = None,
    ) -> np.ndarray:
        # A) Scalars at window end
        t_frac = float(t) / float(max(int(T), 1))
        log_train_end = safe_log(train_loss_end)
        log_val_end = safe_log(val_loss_end)
        gen_gap = clip(log_val_end - log_train_end, -20.0, 20.0)
        val_metric = clip(float(val_metric), 0.0, 1.0)

        # B) Window trend stats
        if train_slope is None:
            if W_executed >= 2:
                x = [float(j) for j in range(W_executed)]
                train_slope = clip(least_squares_slope(x, train_log_losses) * float(W_executed), -2.0, 2.0)
            else:
                train_slope = 0.0
        if val_slope is None:
            if len(val_log_losses) >= 2:
                # val_log_x contains actual step indices. Scale by the span of evaluations.
                val_span = val_log_x[-1] - val_log_x[0] if len(val_log_x) >= 2 else float(W_executed)
                val_slope = clip(least_squares_slope(val_log_x, val_log_losses) * float(val_span), -2.0, 2.0)
            else:
                val_slope = 0.0
        if curvature is None:
            if W_executed >= 3:
                curvature = clip(
                    float(train_log_losses[-1] - 2.0 * train_log_losses[W_executed // 2] + train_log_losses[0]),
                    -20.0,
                    20.0,
                )
            else:
                curvature = 0.0
        if update_ratio_mean is None:
            update_ratio_mean = float(np.mean(update_ratio_logs)) if update_ratio_logs else 0.0
        if grad_norm_mean is None:
            grad_norm_mean = float(np.mean(grad_norm_logs)) if grad_norm_logs else 0.0
        if grad_norm_log_var is None:
            grad_var = float(np.var(np.asarray(grad_norms_raw, dtype=np.float64))) if len(grad_norms_raw) >= 2 else 0.0
            grad_norm_log_var = safe_log(grad_var + 1e-12)
        if clip_frac is None:
            clip_frac = float(clip_applied) / float(W_executed) if W_executed > 0 else 0.0

        b_feats = [
            float(train_slope),
            float(val_slope),
            float(curvature),
            float(update_ratio_mean),
            float(grad_norm_mean),
            float(grad_norm_log_var),
            float(clip_frac),
            float(nan_inf_flag),
        ]

        # C) One-hots for the last action applied
        last = self._last_action
        if last is None:
            last = decode_action([0, 0, 0, 0, 0, 0, 0], self.buckets)
        onehots = np.concatenate(
            [
                one_hot(last.opt_id, self.obs_spec.n_opt),
                one_hot(last.lr_id, self.obs_spec.n_lr),
                one_hot(last.wd_id, self.obs_spec.n_wd),
                one_hot(last.clip_id, self.obs_spec.n_clip),
                one_hot(last.sched_id, self.obs_spec.n_sched),
                one_hot(last.win_id, self.obs_spec.n_win),
                one_hot(last.step_id, self.obs_spec.n_step),
            ]
        )

        # D) Short history of previous 2 windows
        # Note: self._history uses appendleft, so index 0 = most recent window, index 1 = one window back.
        hist = np.zeros((10,), dtype=np.float32)
        for j, ws in enumerate(list(self._history)[:2]):
            off = j * 5
            hist[off + 0] = float(ws.train_loss_slope)
            hist[off + 1] = float(ws.val_loss_slope)
            hist[off + 2] = float(ws.update_ratio_mean)
            hist[off + 3] = float(ws.grad_norm_mean)
            hist[off + 4] = float(ws.clip_frac)

        obs = np.concatenate(
            [
                np.asarray([t_frac, log_train_end, log_val_end, gen_gap, val_metric], dtype=np.float32),
                np.asarray(b_feats, dtype=np.float32),
                onehots.astype(np.float32),
                hist.astype(np.float32),
            ]
        ).astype(np.float32)

        if obs.shape != (self.obs_spec.dim,):
            raise AssertionError(f"Bad obs shape {obs.shape}")
        return obs

    def close(self):
        self._optimizer = None
        self._opt_wrapper = None
        self._model = None
        self._task = None
