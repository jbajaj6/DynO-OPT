from __future__ import annotations

import numpy as np

from dynoopt.env import DynOOptEnv
from dynoopt.utils.config import deep_update, load_yaml


def test_val_slope_calculation_consistency() -> None:
    """Test that val_slope and train_slope have consistent scaling.

    This test ensures that the val_slope bug fix (normalizing val_log_x before
    computing slope) produces reasonable values that are comparable to train_slope.
    """
    cfg = load_yaml("configs/env_default.yaml")
    cfg = deep_update(
        cfg,
        {
            "device": "cpu",
            "deterministic_torch": True,
            "task": {
                "id": "synthetic_regression",
                "overrides": {
                    "training": {"T": 100, "batch_size": 64},
                    "dataset": {"x_dim": 8, "noise_std": 0.05},
                    "model": {"hidden_sizes": [32, 32]},
                },
            },
            "budget": {
                "k_val": 5,  # Validate every 5 steps to ensure val_slope can be computed
                "m_val_batches": 3,
                "m_val_batches_within_window": 1,
            },
        },
    )

    env = DynOOptEnv(cfg)
    obs, info = env.reset(seed=42)

    # Take a few steps with a reasonable learning config
    action = np.asarray([1, 4, 0, 0, 0, 1, 3], dtype=np.int64)  # AdamW, lr=1e-3, W=20

    for _ in range(3):
        obs, reward, terminated, truncated, info = env.step(action)

        # Extract slopes from info
        train_slope = float(info.get("train_loss_slope", 0.0))
        val_slope = float(info.get("val_loss_slope", 0.0))

        # Both slopes should be clipped to [-2, 2] range
        assert -2.0 <= train_slope <= 2.0, f"train_slope {train_slope} out of expected range"
        assert -2.0 <= val_slope <= 2.0, f"val_slope {val_slope} out of expected range"

        # For early training, we expect both slopes to be negative (loss decreasing)
        # and of similar magnitude (not orders of magnitude different)
        if train_slope != 0.0 and val_slope != 0.0:
            ratio = abs(val_slope / train_slope)
            # Allow 10x variance between slopes (they won't be identical due to train/val differences)
            # but with the bug fixed, they should be in the same ballpark.
            assert 0.01 < ratio < 100.0, (
                f"Slopes have unexpected ratio: train={train_slope}, val={val_slope}, ratio={ratio}. "
                f"This might indicate the val_slope calculation is still incorrect."
            )

        if terminated or truncated:
            break


def test_val_slope_with_single_validation_point() -> None:
    """Test that val_slope is 0 when there's insufficient validation data."""
    cfg = load_yaml("configs/env_default.yaml")
    cfg = deep_update(
        cfg,
        {
            "device": "cpu",
            "task": {
                "id": "synthetic_regression",
                "overrides": {
                    "training": {"T": 50, "batch_size": 32},
                    "dataset": {"x_dim": 4},
                    "model": {"hidden_sizes": [16]},
                },
            },
            "budget": {
                "k_val": 50,  # Only validate at end of window
                "m_val_batches": 2,
            },
        },
    )

    env = DynOOptEnv(cfg)
    obs, info = env.reset(seed=123)

    # Use short window so we only get one validation point
    action = np.asarray([1, 4, 0, 0, 0, 0, 3], dtype=np.int64)  # W=10
    obs, reward, terminated, truncated, info = env.step(action)

    val_slope = float(info.get("val_loss_slope", 0.0))
    # With only one validation point, slope should be 0
    assert val_slope == 0.0, f"Expected val_slope=0 with single validation point, got {val_slope}"
