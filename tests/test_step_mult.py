from __future__ import annotations

import math

import torch
from torch import nn

from dynoopt.optim_wrappers import StepMultiplierWrapper


def test_step_mult_scales_update_norm() -> None:
    torch.manual_seed(0)
    model = nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.0)

    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    wrap = StepMultiplierWrapper(opt, model)

    x = torch.tensor([[1.0]])
    y = torch.tensor([[0.0]])
    loss = (model(x) - y).pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()

    res = wrap.step(step_mult=2.0)
    # The applied update should be exactly scaled (within float tolerance).
    assert res.raw_update_norm > 0.0
    ratio = res.applied_update_norm / res.raw_update_norm
    assert math.isclose(ratio, 2.0, rel_tol=1e-4, abs_tol=1e-6)

