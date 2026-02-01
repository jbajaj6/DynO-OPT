from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn


@dataclass
class TaskBatch:
    """Generic batch wrapper (task-specific contents in tensors)."""

    x: torch.Tensor
    y: torch.Tensor


class TaskEpisode(Protocol):
    task_id: str
    T: int
    batch_size: int
    device: torch.device
    model: nn.Module

    def next_train_batch(self) -> TaskBatch: ...

    def val_batches(self) -> list[TaskBatch]: ...

    def val_batches_within_window(self) -> list[TaskBatch]: ...

    def loss(self, model: nn.Module, batch: TaskBatch) -> torch.Tensor: ...

    def metric(self, model: nn.Module, batch: TaskBatch) -> float: ...

