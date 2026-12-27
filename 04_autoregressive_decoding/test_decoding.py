import pytest

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Starter TODO: remove this marker after implementation")

import torch
from decoding import generate

class FixedModel(torch.nn.Module):
    def forward(self, x):
        logits = torch.zeros(*x.shape, 5, device=x.device)
        logits[...,3] = 10
        return logits

def test_greedy():
    x = torch.tensor([[1,2]])
    out = generate(FixedModel(), x, 3)
    assert out.tolist() == [[1,2,3,3,3]]
