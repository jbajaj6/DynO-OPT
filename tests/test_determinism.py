from __future__ import annotations

import numpy as np

from dynoopt.env import DynOOptEnv
from dynoopt.utils.config import deep_update, load_yaml


def _make_fast_regression_cfg() -> dict:
    cfg = load_yaml("configs/env_default.yaml")
    return deep_update(
        cfg,
        {
            "device": "cpu",
            "deterministic_torch": True,
            "task": {
                "id": "synthetic_regression",
                "overrides": {
                    "training": {"T": 80, "batch_size": 32},
                    "dataset": {"x_dim": 8, "noise_std": 0.0},
                    "model": {"hidden_sizes": [32, 32]},
                },
            },
        },
    )


def test_determinism_fixed_actions() -> None:
    cfg = _make_fast_regression_cfg()
    actions = [
        np.asarray([1, 4, 0, 0, 0, 0, 3], dtype=np.int64),  # AdamW, 1e-3, no wd/clip, const, 10, 1.0
        np.asarray([0, 5, 0, 3, 0, 0, 3], dtype=np.int64),  # SGD, 3e-3, clip=1.0
        np.asarray([2, 4, 0, 0, 2, 0, 4], dtype=np.int64),  # RMSprop, 1e-3, decay, step_mult=1.5
    ]

    def run_once() -> list[float]:
        env = DynOOptEnv(cfg)
        obs, info = env.reset(seed=42)
        losses: list[float] = []
        for a in actions:
            obs, r, term, trunc, info = env.step(a)
            losses.append(float(info["val_loss_end"]))
            if term or trunc:
                break
        return losses

    l1 = run_once()
    l2 = run_once()
    assert len(l1) == len(l2)
    assert np.allclose(l1, l2, rtol=0.0, atol=0.0)

