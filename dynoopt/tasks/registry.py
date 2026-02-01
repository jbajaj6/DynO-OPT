from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from dynoopt.tasks.task_base import TaskEpisode
from dynoopt.tasks.task_fashionmnist import make_fashionmnist_episode
from dynoopt.tasks.task_synth_regression import make_synth_regression_episode
from dynoopt.tasks.task_tiny_char_lm import make_tiny_char_lm_episode
from dynoopt.utils.config import deep_update, load_yaml

TASK_IDS = ["fashionmnist_cnn", "synthetic_regression", "tiny_char_lm"]


def load_task_specs(path: str | Path = Path("configs/tasks.yaml")) -> dict[str, Any]:
    specs = load_yaml(path)
    for tid in TASK_IDS:
        if tid not in specs:
            raise KeyError(f"Missing task spec for {tid} in {path}")
    return specs


def make_task_episode(
    task_id: str,
    *,
    seed: int,
    device: torch.device,
    m_val_batches: int,
    m_val_batches_within_window: int,
    task_specs: dict[str, Any] | None = None,
    task_overrides: dict[str, Any] | None = None,
) -> TaskEpisode:
    if task_id not in TASK_IDS:
        raise ValueError(f"Unknown task_id={task_id}. Expected one of {TASK_IDS}.")

    specs = task_specs or load_task_specs()
    spec = specs[task_id]
    if task_overrides:
        spec = deep_update(spec, task_overrides)

    if task_id == "fashionmnist_cnn":
        return make_fashionmnist_episode(
            spec=spec,
            seed=seed,
            device=device,
            m_val_batches=m_val_batches,
            m_val_batches_within_window=m_val_batches_within_window,
        )
    if task_id == "synthetic_regression":
        return make_synth_regression_episode(
            spec=spec,
            seed=seed,
            device=device,
            m_val_batches=m_val_batches,
            m_val_batches_within_window=m_val_batches_within_window,
        )
    if task_id == "tiny_char_lm":
        return make_tiny_char_lm_episode(
            spec=spec,
            seed=seed,
            device=device,
            m_val_batches=m_val_batches,
            m_val_batches_within_window=m_val_batches_within_window,
        )
    raise AssertionError("unreachable")

