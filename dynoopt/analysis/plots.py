from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from dynoopt.schedules import lr_at_step


def _ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def plot_episode_replay(records: list[dict[str, Any]], *, out_path: str | Path, title: str = "") -> None:
    if not records:
        raise ValueError("Empty records")

    t = np.asarray([0] + [int(r["t"]) for r in records], dtype=np.int64)
    v = np.asarray([float(records[0].get("init_val_loss", records[0].get("val_loss_end", np.nan)))] + [float(r["val_loss_end"]) for r in records])

    # Build per-step LR + step_mult traces by reconstructing within-window schedule.
    step_lrs: list[float] = []
    step_mults: list[float] = []
    step_clip: list[float] = []
    step_opt: list[int] = []

    prev_t = 0
    for r in records:
        W = int(r.get("W", 0))
        dec = r.get("action_decoded", {})
        lr = float(dec.get("lr", 0.0))
        sched = str(dec.get("schedule_mode", "constant"))
        step_mult = float(dec.get("step_mult", 1.0))
        clip = float(dec.get("grad_clip", 0.0))
        opt_name = str(dec.get("opt_name", ""))
        opt_id = {"sgd_momentum": 0, "adamw": 1, "rmsprop": 2}.get(opt_name, -1)
        for i in range(max(W, 0)):
            step_lrs.append(lr_at_step(base_lr=lr, mode=sched, i=i, W=max(W, 1)))
            step_mults.append(step_mult)
            step_clip.append(clip)
            step_opt.append(opt_id)
        prev_t = int(r.get("t", prev_t))

    fig, axs = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    if title:
        fig.suptitle(title)

    ax = axs[0, 0]
    ax.plot(t, v, marker="o", linewidth=1.5)
    ax.set_xlabel("Optimizer steps")
    ax.set_ylabel("Val loss (proxy)")
    ax.grid(True, alpha=0.3)

    ax = axs[0, 1]
    if step_opt:
        ax.step(np.arange(len(step_opt)), step_opt, where="post")
    ax.set_xlabel("Step")
    ax.set_ylabel("Optimizer id")
    ax.set_yticks([0, 1, 2], labels=["SGD", "AdamW", "RMSprop"])
    ax.grid(True, alpha=0.3)

    ax = axs[1, 0]
    if step_lrs:
        ax.plot(step_lrs, linewidth=1.0)
    ax.set_xlabel("Step")
    ax.set_ylabel("LR (scheduled)")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    if step_mults:
        ax2.plot(step_mults, color="tab:orange", linewidth=1.0, alpha=0.8)
    ax2.set_ylabel("step_mult")

    ax = axs[1, 1]
    if records:
        xs = [int(r.get("t", 0)) for r in records]
        ys = [float(r.get("clip_frac", 0.0)) for r in records]
        ax.plot(xs, ys, marker="o", linewidth=1.0)
    ax.set_xlabel("Optimizer steps")
    ax.set_ylabel("clip_frac")
    ax.grid(True, alpha=0.3)

    p = _ensure_parent(out_path)
    fig.savefig(p, dpi=160)
    plt.close(fig)


def plot_policy_fingerprint(
    records: list[dict[str, Any]],
    *,
    out_path: str | Path,
    title: str = "",
    dims: list[str] | None = None,
) -> None:
    if not records:
        raise ValueError("Empty records")
    dims = dims or ["opt_id", "lr_id", "wd_id", "clip_id", "sched_id", "win_id", "step_id"]

    # Extract ids per window.
    ids = {d: [] for d in dims}
    for r in records:
        a = r.get("action_ids", {})
        for d in dims:
            if d in a:
                ids[d].append(int(a[d]))

    n = len(dims)
    fig, axs = plt.subplots(n, 1, figsize=(9, 2.2 * n), constrained_layout=True)
    if n == 1:
        axs = [axs]
    if title:
        fig.suptitle(title)

    for ax, d in zip(axs, dims):
        arr = np.asarray(ids[d], dtype=np.int64)
        if arr.size == 0:
            ax.set_title(d)
            continue
        counts = np.bincount(arr, minlength=int(arr.max()) + 1)
        ax.bar(np.arange(len(counts)), counts)
        ax.set_title(d)
        ax.set_xlabel("bucket id")
        ax.set_ylabel("count")
        ax.grid(True, alpha=0.2)

    p = _ensure_parent(out_path)
    fig.savefig(p, dpi=160)
    plt.close(fig)

