from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EpisodeMetrics:
    final_val_loss: float
    auc_val_loss: float
    time_to_threshold: float | None
    diverged: bool


def compute_episode_metrics(
    *,
    records: list[dict[str, Any]],
    init_val_loss: float | None = None,
    threshold: float | None = None,
) -> EpisodeMetrics:
    if not records:
        raise ValueError("Empty records")

    diverged = bool(any(bool(r.get("diverged", False)) for r in records))

    ts = np.asarray([float(r.get("t", 0.0)) for r in records], dtype=np.float64)
    vals = np.asarray([float(r.get("val_loss_end", np.inf)) for r in records], dtype=np.float64)

    if init_val_loss is not None:
        ts = np.concatenate([[0.0], ts])
        vals = np.concatenate([[float(init_val_loss)], vals])

    # AUC over steps (trapezoid). Lower is better.
    auc = float(np.trapz(vals, ts)) if len(ts) >= 2 else float("nan")

    ttl: float | None = None
    if threshold is not None:
        idx = np.where(vals <= float(threshold))[0]
        if idx.size > 0:
            ttl = float(ts[int(idx[0])])

    return EpisodeMetrics(
        final_val_loss=float(vals[-1]),
        auc_val_loss=float(auc),
        time_to_threshold=ttl,
        diverged=diverged,
    )

