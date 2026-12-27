import pytest

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Starter TODO: remove this marker after implementation")

import torch
from transformer import build_model

def test_shape_and_causality():
    torch.manual_seed(42)
    model = build_model(16, 8)
    model.eval()
    x = torch.randint(0,16,(2,8))
    y = model(x)
    assert y.shape == (2,8,16)
    changed = x.clone()
    changed[:,4:] = (changed[:,4:] + 1) % 16
    torch.testing.assert_close(y[:,:4], model(changed)[:,:4])
