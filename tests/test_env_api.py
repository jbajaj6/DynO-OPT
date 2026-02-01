from __future__ import annotations

import numpy as np

from dynoopt.env import DynOOptEnv
from dynoopt.utils.config import deep_update, load_yaml


def test_env_reset_step_api() -> None:
    cfg = load_yaml("configs/env_default.yaml")
    cfg = deep_update(
        cfg,
        {
            "device": "cpu",
            "task": {
                "id": "synthetic_regression",
                "overrides": {
                    "training": {"T": 50, "batch_size": 64},
                    "dataset": {"x_dim": 8},
                    "model": {"hidden_sizes": [32, 32]},
                },
            },
        },
    )

    env = DynOOptEnv(cfg)
    obs, info = env.reset(seed=123)
    assert isinstance(obs, np.ndarray)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert "task_id" in info

    action = env.action_space.sample()
    obs2, reward, terminated, truncated, info2 = env.step(action)
    assert isinstance(obs2, np.ndarray)
    assert obs2.dtype == np.float32
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info2, dict)

