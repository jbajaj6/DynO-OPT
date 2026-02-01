from __future__ import annotations

import math


def lr_at_step(*, base_lr: float, mode: str, i: int, W: int) -> float:
    """Deterministic within-window learning-rate schedule.

    Args:
      base_lr: bucket LR chosen by the agent.
      mode: constant|warmup|decay
      i: 0-based step index within window, ranges from 0 to W-1 (inclusive).
      W: window length (number of steps).
    """
    if W <= 0:
        raise ValueError("W must be > 0")
    if i < 0 or i >= W:
        raise ValueError("i out of range")
    if mode == "constant":
        return float(base_lr)

    if W == 1:
        return float(base_lr)

    progress = float(i) / float(W - 1)
    if mode == "warmup":
        return float(base_lr) * (0.1 + 0.9 * progress)
    if mode == "decay":
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(base_lr) * (0.1 + 0.9 * cos)

    raise ValueError(f"Unknown schedule mode: {mode}")

