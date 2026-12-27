import pytest

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Starter TODO: remove this marker after implementation")

import torch
from lora import make_lora_linear

def test_initial_equivalence_and_parameter_count():
    torch.manual_seed(42)
    base = torch.nn.Linear(8,6)
    x = torch.randn(4,8)
    expected = base(x).detach()
    adapted = make_lora_linear(base, rank=2)
    torch.testing.assert_close(adapted(x), expected)
    assert sum(p.numel() for p in adapted.parameters() if p.requires_grad) == 2*(8+6)
    adapted(x).sum().backward()
    assert all(p.grad is None for p in base.parameters())
