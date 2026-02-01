from __future__ import annotations

import numpy as np

from dynoopt.action import ActionBuckets, decode_action
from dynoopt.utils.config import load_yaml


def test_decode_action_buckets() -> None:
    cfg = load_yaml("configs/env_default.yaml")
    b = cfg["action_buckets"]
    buckets = ActionBuckets(
        optimizers=list(b["optimizers"]),
        lr=[float(x) for x in b["lr"]],
        weight_decay=[float(x) for x in b["weight_decay"]],
        grad_clip=[float(x) for x in b["grad_clip"]],
        schedule_mode=list(b["schedule_mode"]),
        window_len=[int(x) for x in b["window_len"]],
        step_mult=[float(x) for x in b["step_mult"]],
    )

    a = decode_action(np.asarray([1, 4, 3, 3, 0, 1, 3], dtype=np.int64), buckets)
    assert a.opt_name == "adamw"
    assert a.lr == 1.0e-3
    assert a.weight_decay == 1.0e-4
    assert a.grad_clip == 1.0
    assert a.schedule_mode == "constant"
    assert a.window_len == 20
    assert a.step_mult == 1.0

