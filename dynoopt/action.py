from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ActionBuckets:
    optimizers: list[str]
    lr: list[float]
    weight_decay: list[float]
    grad_clip: list[float]
    schedule_mode: list[str]
    window_len: list[int]
    step_mult: list[float]

    @property
    def nvec(self) -> np.ndarray:
        return np.asarray(
            [
                len(self.optimizers),
                len(self.lr),
                len(self.weight_decay),
                len(self.grad_clip),
                len(self.schedule_mode),
                len(self.window_len),
                len(self.step_mult),
            ],
            dtype=np.int64,
        )


@dataclass(frozen=True)
class ActionDecoded:
    opt_id: int
    lr_id: int
    wd_id: int
    clip_id: int
    sched_id: int
    win_id: int
    step_id: int

    opt_name: str
    lr: float
    weight_decay: float
    grad_clip: float
    schedule_mode: str
    window_len: int
    step_mult: float


def decode_action(action: Sequence[int] | np.ndarray, buckets: ActionBuckets) -> ActionDecoded:
    a = np.asarray(action, dtype=np.int64).reshape(-1)
    if a.shape[0] != 7:
        raise ValueError(f"Expected action shape (7,), got {a.shape}")

    opt_id, lr_id, wd_id, clip_id, sched_id, win_id, step_id = [int(x) for x in a.tolist()]
    if not (0 <= opt_id < len(buckets.optimizers)):
        raise ValueError("opt_id out of range")
    if not (0 <= lr_id < len(buckets.lr)):
        raise ValueError("lr_id out of range")
    if not (0 <= wd_id < len(buckets.weight_decay)):
        raise ValueError("wd_id out of range")
    if not (0 <= clip_id < len(buckets.grad_clip)):
        raise ValueError("clip_id out of range")
    if not (0 <= sched_id < len(buckets.schedule_mode)):
        raise ValueError("sched_id out of range")
    if not (0 <= win_id < len(buckets.window_len)):
        raise ValueError("win_id out of range")
    if not (0 <= step_id < len(buckets.step_mult)):
        raise ValueError("step_id out of range")

    return ActionDecoded(
        opt_id=opt_id,
        lr_id=lr_id,
        wd_id=wd_id,
        clip_id=clip_id,
        sched_id=sched_id,
        win_id=win_id,
        step_id=step_id,
        opt_name=buckets.optimizers[opt_id],
        lr=float(buckets.lr[lr_id]),
        weight_decay=float(buckets.weight_decay[wd_id]),
        grad_clip=float(buckets.grad_clip[clip_id]),
        schedule_mode=buckets.schedule_mode[sched_id],
        window_len=int(buckets.window_len[win_id]),
        step_mult=float(buckets.step_mult[step_id]),
    )


def one_hot(index: int, size: int) -> np.ndarray:
    v = np.zeros((size,), dtype=np.float32)
    if 0 <= index < size:
        v[index] = 1.0
    return v

