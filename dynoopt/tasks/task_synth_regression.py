from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from dynoopt.tasks.task_base import TaskBatch
from dynoopt.utils.seeding import make_torch_generator


class RegressionMLP(nn.Module):
    def __init__(self, *, x_dim: int, hidden_sizes: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = x_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class _SynthRegressionEpisode:
    task_id: str
    T: int
    batch_size: int
    device: torch.device
    model: nn.Module
    _x_dim: int
    _noise_std: float
    _g_train: torch.Generator
    _w1: torch.Tensor
    _w2: torch.Tensor
    _val_fixed: list[TaskBatch]
    _val_fixed_within_window: list[TaskBatch]

    def _make_batch(self, *, batch_size: int, generator: torch.Generator) -> TaskBatch:
        x = torch.randn((batch_size, self._x_dim), generator=generator, device=self.device)
        y_clean = torch.sin(x @ self._w1) + 0.5 * (x @ self._w2) ** 2
        noise = self._noise_std * torch.randn((batch_size,), generator=generator, device=self.device)
        y = y_clean + noise
        return TaskBatch(x=x, y=y)

    def next_train_batch(self) -> TaskBatch:
        return self._make_batch(batch_size=self.batch_size, generator=self._g_train)

    def val_batches(self) -> list[TaskBatch]:
        return list(self._val_fixed)

    def val_batches_within_window(self) -> list[TaskBatch]:
        return list(self._val_fixed_within_window)

    def loss(self, model: nn.Module, batch: TaskBatch) -> torch.Tensor:
        pred = model(batch.x)
        return nn.functional.mse_loss(pred, batch.y)

    def metric(self, model: nn.Module, batch: TaskBatch) -> float:
        with torch.no_grad():
            pred = model(batch.x)
            mse = nn.functional.mse_loss(pred, batch.y).item()
        # In (0,1], higher is better.
        return float(1.0 / (1.0 + mse))


def make_synth_regression_episode(
    *,
    spec: dict[str, Any],
    seed: int,
    device: torch.device,
    m_val_batches: int,
    m_val_batches_within_window: int,
) -> _SynthRegressionEpisode:
    training = spec["training"]
    dataset = spec["dataset"]
    model_cfg = spec["model"]

    x_dim = int(dataset["x_dim"])
    noise_std = float(dataset["noise_std"])

    g_params = make_torch_generator(seed + 100)
    w1 = torch.randn((x_dim,), generator=g_params, device=device) / (x_dim**0.5)
    w2 = torch.randn((x_dim,), generator=g_params, device=device) / (x_dim**0.5)

    batch_size = int(training["batch_size"])
    g_train = make_torch_generator(seed + 200)

    g_val = make_torch_generator(seed + 300)
    val_fixed: list[TaskBatch] = []
    for _ in range(int(m_val_batches)):
        x = torch.randn((batch_size, x_dim), generator=g_val, device=device)
        y_clean = torch.sin(x @ w1) + 0.5 * (x @ w2) ** 2
        y = y_clean  # no noise on validation for stability
        val_fixed.append(TaskBatch(x=x, y=y))

    val_fixed_w: list[TaskBatch] = []
    for _ in range(int(m_val_batches_within_window)):
        x = torch.randn((batch_size, x_dim), generator=g_val, device=device)
        y_clean = torch.sin(x @ w1) + 0.5 * (x @ w2) ** 2
        y = y_clean
        val_fixed_w.append(TaskBatch(x=x, y=y))

    model = RegressionMLP(x_dim=x_dim, hidden_sizes=list(model_cfg["hidden_sizes"])).to(device)

    return _SynthRegressionEpisode(
        task_id="synthetic_regression",
        T=int(training["T"]),
        batch_size=batch_size,
        device=device,
        model=model,
        _x_dim=x_dim,
        _noise_std=noise_std,
        _g_train=g_train,
        _w1=w1,
        _w2=w2,
        _val_fixed=val_fixed,
        _val_fixed_within_window=val_fixed_w,
    )

