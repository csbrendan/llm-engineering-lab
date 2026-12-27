import pytest

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Starter TODO: remove this marker after implementation")

import torch
from grpo import group_advantages

def test_group_advantages():
    r = torch.tensor([[1.,2.,3.],[4.,4.,4.]], requires_grad=True)
    a = group_advantages(r)
    assert not a.requires_grad
    torch.testing.assert_close(a.mean(1), torch.zeros(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(a[0].std(unbiased=False), torch.tensor(1.))
    torch.testing.assert_close(a[1], torch.zeros(3))
