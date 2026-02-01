from __future__ import annotations

from dataclasses import dataclass

import math

from dynoopt.stats import clip, safe_log


@dataclass(frozen=True)
class RewardConfig:
    kind: str  # A|B|C
    divergence_penalty_A: float
    divergence_penalty_B: float
    divergence_penalty_C: float
    clip_lo: float
    clip_hi: float
    stability_penalty_clip_frac: float
    stability_penalty_grad_var: float
    threshold: float


@dataclass
class RewardState:
    prev_val_loss: float
    init_val_loss: float
    threshold_hit: bool = False


def compute_reward(
    *,
    cfg: RewardConfig,
    state: RewardState,
    val_loss_new: float,
    W: int,
    clip_frac: float,
    grad_norm_log_var: float,
    terminated: bool,
    diverged: bool,
) -> float:
    if diverged:
        if cfg.kind == "A":
            return float(cfg.divergence_penalty_A)
        if cfg.kind == "B":
            return float(cfg.divergence_penalty_B)
        if cfg.kind == "C":
            return float(cfg.divergence_penalty_C)
        return float(cfg.divergence_penalty_A)

    log_prev = safe_log(state.prev_val_loss)
    log_new = safe_log(val_loss_new)

    r = 0.0
    if cfg.kind == "A":
        r = (log_prev - log_new) / max(int(W), 1)
        r -= float(cfg.stability_penalty_clip_frac) * float(clip_frac)
        # Clip grad_norm_log_var before exp to prevent numerical overflow (exp(20) ≈ 485M).
        safe_grad_log_var = min(float(grad_norm_log_var), 10.0)
        r -= float(cfg.stability_penalty_grad_var) * float(math.exp(safe_grad_log_var))
        r = clip(r, cfg.clip_lo, cfg.clip_hi)
    elif cfg.kind == "B":
        r = 0.2 * (log_prev - log_new) / max(int(W), 1)
        if terminated:
            r += safe_log(state.init_val_loss) - safe_log(val_loss_new)
        r = clip(r, cfg.clip_lo, cfg.clip_hi)
    elif cfg.kind == "C":
        if (not state.threshold_hit) and (val_loss_new <= float(cfg.threshold)):
            r += 1.0
            state.threshold_hit = True
        r -= 0.01
        if clip_frac > 0.5:
            r -= 0.05
        r = clip(r, cfg.clip_lo, cfg.clip_hi)
    else:
        raise ValueError(f"Unknown reward kind: {cfg.kind}")

    state.prev_val_loss = float(val_loss_new)
    return float(r)
