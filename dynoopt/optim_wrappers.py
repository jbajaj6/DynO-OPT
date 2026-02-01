from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn


def _iter_params(model: nn.Module) -> list[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def total_param_norm(params: Iterable[torch.nn.Parameter]) -> float:
    sq = 0.0
    for p in params:
        v = p.detach()
        sq += float((v * v).sum().item())
    return float(sq**0.5)


def total_grad_norm(params: Iterable[torch.nn.Parameter]) -> float:
    sq = 0.0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach()
        sq += float((g * g).sum().item())
    return float(sq**0.5)


@dataclass
class StepResult:
    raw_update_norm: float
    applied_update_norm: float
    param_norm_before: float


class StepMultiplierWrapper:
    """Applies a step-size multiplier by scaling the optimizer's *applied* update.

    Implementation (Option 1):
      1) snapshot params
      2) run optimizer.step() -> raw update applied
      3) rewind and re-apply scaled update
    """

    def __init__(self, optimizer: torch.optim.Optimizer, model: nn.Module) -> None:
        self.optimizer = optimizer
        self._params = _iter_params(model)

    def step(self, *, step_mult: float) -> StepResult:
        if step_mult <= 0:
            raise ValueError("step_mult must be > 0")

        old = [p.detach().clone() for p in self._params]
        param_norm_before = float(sum((o * o).sum().item() for o in old) ** 0.5)

        self.optimizer.step()

        raw_sq = 0.0
        for o, p in zip(old, self._params):
            u = o - p.detach()
            raw_sq += float((u * u).sum().item())

        raw_update_norm = float(raw_sq**0.5)

        # Optimization: skip rewind-and-reapply when step_mult == 1.0 (common case).
        if step_mult == 1.0:
            applied_sq = raw_sq
        else:
            for o, p in zip(old, self._params):
                u = o - p.detach()
                p.data.copy_(o - float(step_mult) * u)

            applied_sq = 0.0
            for o, p in zip(old, self._params):
                u = o - p.detach()
                applied_sq += float((u * u).sum().item())

        return StepResult(
            raw_update_norm=raw_update_norm,
            applied_update_norm=float(applied_sq**0.5),
            param_norm_before=param_norm_before,
        )

