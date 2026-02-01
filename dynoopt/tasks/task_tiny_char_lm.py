from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import math
import torch
from torch import nn

from dynoopt.tasks.task_base import TaskBatch
from dynoopt.utils.seeding import make_torch_generator


def _resolve_text_path(path: str) -> Path:
    p = Path(path)
    if p.exists():
        return p
    if path.startswith("dynoopt/"):
        # When installed editable, repo-relative path usually exists; otherwise use importlib.resources.
        repo_rel = Path(path)
        if repo_rel.exists():
            return repo_rel
        import importlib.resources as ir

        pkg, rel = "dynoopt", path[len("dynoopt/") :]
        return Path(ir.files(pkg) / rel)
    raise FileNotFoundError(f"Text file not found: {path}")


class TinyCharLM(nn.Module):
    def __init__(self, *, vocab_size: int, emb_dim: int, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.rnn = nn.GRU(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x_tokens: torch.Tensor) -> torch.Tensor:
        # x_tokens: [B, S]
        x = self.emb(x_tokens)
        h, _ = self.rnn(x)
        return self.head(h)  # [B, S, V]


@dataclass
class _TinyCharLMEpisode:
    task_id: str
    T: int
    batch_size: int
    device: torch.device
    model: nn.Module
    _train_tokens: torch.Tensor
    _val_tokens: torch.Tensor
    _seq_len: int
    _g_train: torch.Generator
    _val_starts: list[int]
    _val_starts_within_window: list[int]

    def _make_batch_from_tokens(self, tokens: torch.Tensor, starts: torch.Tensor) -> TaskBatch:
        bs = starts.shape[0]
        x = torch.empty((bs, self._seq_len), dtype=torch.long, device=self.device)
        y = torch.empty((bs, self._seq_len), dtype=torch.long, device=self.device)
        for i, s in enumerate(starts.tolist()):
            seq = tokens[s : s + self._seq_len + 1]
            x[i] = seq[:-1]
            y[i] = seq[1:]
        return TaskBatch(x=x, y=y)

    def next_train_batch(self) -> TaskBatch:
        max_start = self._train_tokens.shape[0] - (self._seq_len + 1)
        starts = torch.randint(0, max_start + 1, (self.batch_size,), generator=self._g_train, device="cpu")
        return self._make_batch_from_tokens(self._train_tokens, starts)

    def val_batches(self) -> list[TaskBatch]:
        out: list[TaskBatch] = []
        max_start = self._val_tokens.shape[0] - (self._seq_len + 1)
        for s in self._val_starts:
            s = int(min(max(s, 0), max_start))
            starts = torch.full((self.batch_size,), s, dtype=torch.long, device="cpu")
            out.append(self._make_batch_from_tokens(self._val_tokens, starts))
        return out

    def val_batches_within_window(self) -> list[TaskBatch]:
        out: list[TaskBatch] = []
        max_start = self._val_tokens.shape[0] - (self._seq_len + 1)
        for s in self._val_starts_within_window:
            s = int(min(max(s, 0), max_start))
            starts = torch.full((self.batch_size,), s, dtype=torch.long, device="cpu")
            out.append(self._make_batch_from_tokens(self._val_tokens, starts))
        return out

    def loss(self, model: nn.Module, batch: TaskBatch) -> torch.Tensor:
        logits = model(batch.x)  # [B,S,V]
        b, s, v = logits.shape
        return nn.functional.cross_entropy(logits.view(b * s, v), batch.y.view(b * s))

    def metric(self, model: nn.Module, batch: TaskBatch) -> float:
        with torch.no_grad():
            nll = self.loss(model, batch).item()
        return float(math.exp(-float(nll)))


def make_tiny_char_lm_episode(
    *,
    spec: dict[str, Any],
    seed: int,
    device: torch.device,
    m_val_batches: int,
    m_val_batches_within_window: int,
) -> _TinyCharLMEpisode:
    training = spec["training"]
    dataset = spec["dataset"]
    model_cfg = spec["model"]

    text_path = _resolve_text_path(str(dataset["text_path"]))
    text = text_path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    tokens = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    val_fraction = float(dataset["val_fraction"])
    split = int(tokens.shape[0] * (1.0 - val_fraction))
    train_tokens = tokens[:split]
    val_tokens = tokens[split:]

    seq_len = int(training["seq_len"])
    batch_size = int(training["batch_size"])

    g_train = make_torch_generator(seed + 777)

    # Fixed validation start positions.
    g_val = make_torch_generator(seed + 888)
    max_start = max(0, val_tokens.shape[0] - (seq_len + 1))
    starts = torch.randint(0, max_start + 1, (int(m_val_batches),), generator=g_val, device="cpu").tolist()
    starts_w = torch.randint(0, max_start + 1, (int(m_val_batches_within_window),), generator=g_val, device="cpu").tolist()

    vocab_size = len(chars)
    model = TinyCharLM(
        vocab_size=vocab_size,
        emb_dim=int(model_cfg["emb_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_layers=int(model_cfg["num_layers"]),
    ).to(device)

    return _TinyCharLMEpisode(
        task_id="tiny_char_lm",
        T=int(training["T"]),
        batch_size=batch_size,
        device=device,
        model=model,
        _train_tokens=train_tokens.to(device="cpu"),
        _val_tokens=val_tokens.to(device="cpu"),
        _seq_len=seq_len,
        _g_train=g_train,
        _val_starts=starts,
        _val_starts_within_window=starts_w,
    )
