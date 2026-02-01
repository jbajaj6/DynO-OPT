from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def clip(x: float, lo: float, hi: float) -> float:
    return float(min(max(x, lo), hi))


def safe_log(x: float, *, eps: float = 1e-12, lo: float = -20.0, hi: float = 20.0) -> float:
    return clip(float(np.log(max(float(x), eps))), lo, hi)


def least_squares_slope(x: list[float], y: list[float]) -> float:
    if len(x) != len(y):
        raise ValueError("x and y length mismatch")
    n = len(x)
    if n < 2:
        return 0.0
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    x_mean = float(x_arr.mean())
    y_mean = float(y_arr.mean())
    denom = float(((x_arr - x_mean) ** 2).sum())
    if denom <= 0:
        return 0.0
    numer = float(((x_arr - x_mean) * (y_arr - y_mean)).sum())
    return float(numer / denom)


@dataclass(frozen=True)
class WindowSummary:
    train_loss_slope: float
    val_loss_slope: float
    update_ratio_mean: float
    grad_norm_mean: float
    clip_frac: float

