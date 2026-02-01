from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torchvision import datasets, transforms

from dynoopt.tasks.batching import IndexBatcher, TensorBatch
from dynoopt.tasks.task_base import TaskBatch
from dynoopt.utils.seeding import make_torch_generator


class FashionMNISTCNN(nn.Module):
    def __init__(self, *, channels: list[int], mlp_hidden: int, num_classes: int) -> None:
        super().__init__()
        c1, c2 = channels
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(c2, 2 * c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear((2 * c2) * 7 * 7, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.head(x)


@dataclass
class _FashionEpisode:
    task_id: str
    T: int
    batch_size: int
    device: torch.device
    model: nn.Module
    _train_x: torch.Tensor
    _train_y: torch.Tensor
    _val_x: torch.Tensor
    _val_y: torch.Tensor
    _train_batcher: IndexBatcher
    _val_fixed: list[TensorBatch]
    _val_fixed_within_window: list[TensorBatch]

    def next_train_batch(self) -> TaskBatch:
        idx = self._train_batcher.next_indices()
        x = self._train_x[idx].to(self.device, non_blocking=True)
        y = self._train_y[idx].to(self.device, non_blocking=True)
        return TaskBatch(x=x, y=y)

    def val_batches(self) -> list[TaskBatch]:
        out: list[TaskBatch] = []
        for b in self._val_fixed:
            out.append(TaskBatch(x=b.x.to(self.device), y=b.y.to(self.device)))
        return out

    def val_batches_within_window(self) -> list[TaskBatch]:
        out: list[TaskBatch] = []
        for b in self._val_fixed_within_window:
            out.append(TaskBatch(x=b.x.to(self.device), y=b.y.to(self.device)))
        return out

    def loss(self, model: nn.Module, batch: TaskBatch) -> torch.Tensor:
        logits = model(batch.x)
        return nn.functional.cross_entropy(logits, batch.y)

    def metric(self, model: nn.Module, batch: TaskBatch) -> float:
        with torch.no_grad():
            logits = model(batch.x)
            preds = logits.argmax(dim=-1)
            acc = (preds == batch.y).float().mean().item()
        return float(acc)


def _load_fashion_subset(
    *, root: str, train_subset: int, val_subset: int, seed: int, download: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tfm = transforms.ToTensor()
    train_ds = datasets.FashionMNIST(root=root, train=True, download=download, transform=tfm)
    val_ds = datasets.FashionMNIST(root=root, train=False, download=download, transform=tfm)

    g = make_torch_generator(seed)
    train_idx = torch.randperm(len(train_ds), generator=g)[:train_subset]
    val_idx = torch.randperm(len(val_ds), generator=g)[:val_subset]

    def _stack(ds: datasets.FashionMNIST, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xs = torch.empty((len(idx), 1, 28, 28), dtype=torch.float32)
        ys = torch.empty((len(idx),), dtype=torch.long)
        for i, j in enumerate(idx.tolist()):
            x, y = ds[j]
            xs[i] = x
            ys[i] = y
        return xs, ys

    train_x, train_y = _stack(train_ds, train_idx)
    val_x, val_y = _stack(val_ds, val_idx)
    return train_x, train_y, val_x, val_y


def make_fashionmnist_episode(
    *,
    spec: dict[str, Any],
    seed: int,
    device: torch.device,
    m_val_batches: int,
    m_val_batches_within_window: int,
) -> _FashionEpisode:
    training = spec["training"]
    dataset = spec["dataset"]
    model_cfg = spec["model"]

    train_x, train_y, val_x, val_y = _load_fashion_subset(
        root=str(dataset["root"]),
        train_subset=int(dataset["train_subset"]),
        val_subset=int(dataset["val_subset"]),
        seed=seed,
        download=bool(dataset.get("download", True)),
    )

    g_train = make_torch_generator(seed + 123)
    train_batcher = IndexBatcher(num_samples=train_x.shape[0], batch_size=int(training["batch_size"]), generator=g_train)

    g_val = make_torch_generator(seed + 456)
    batch_size = int(training["batch_size"])
    val_take = batch_size * int(m_val_batches)
    val_idx = torch.randperm(val_x.shape[0], generator=g_val)[:val_take]
    val_fixed: list[TensorBatch] = []
    for i in range(int(m_val_batches)):
        bidx = val_idx[i * batch_size : (i + 1) * batch_size]
        val_fixed.append(TensorBatch(x=val_x[bidx], y=val_y[bidx]))

    val_take_w = batch_size * int(m_val_batches_within_window)
    val_idx_w = torch.randperm(val_x.shape[0], generator=g_val)[:val_take_w]
    val_fixed_w: list[TensorBatch] = []
    for i in range(int(m_val_batches_within_window)):
        bidx = val_idx_w[i * batch_size : (i + 1) * batch_size]
        val_fixed_w.append(TensorBatch(x=val_x[bidx], y=val_y[bidx]))

    model = FashionMNISTCNN(
        channels=list(model_cfg["channels"]),
        mlp_hidden=int(model_cfg["mlp_hidden"]),
        num_classes=int(training["num_classes"]),
    ).to(device)

    return _FashionEpisode(
        task_id="fashionmnist_cnn",
        T=int(training["T"]),
        batch_size=batch_size,
        device=device,
        model=model,
        _train_x=train_x,
        _train_y=train_y,
        _val_x=val_x,
        _val_y=val_y,
        _train_batcher=train_batcher,
        _val_fixed=val_fixed,
        _val_fixed_within_window=val_fixed_w,
    )
