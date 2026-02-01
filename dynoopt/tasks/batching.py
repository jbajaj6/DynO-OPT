from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class TensorBatch:
    x: torch.Tensor
    y: torch.Tensor


class IndexBatcher:
    """Deterministic shuffled batching over a fixed tensor dataset."""

    def __init__(self, num_samples: int, batch_size: int, generator: torch.Generator) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be > 0")
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        self.num_samples = int(num_samples)
        self.batch_size = int(batch_size)
        self._g = generator

        self._perm = torch.randperm(self.num_samples, generator=self._g)
        self._pos = 0

    def next_indices(self) -> torch.Tensor:
        if self._pos + self.batch_size > self.num_samples:
            self._perm = torch.randperm(self.num_samples, generator=self._g)
            self._pos = 0
        idx = self._perm[self._pos : self._pos + self.batch_size]
        self._pos += self.batch_size
        return idx

