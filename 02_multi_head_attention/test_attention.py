import pytest

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Starter TODO: remove this marker after implementation")

import torch
import torch.nn.functional as F
from attention import scaled_dot_product_attention

def test_matches_reference():
    torch.manual_seed(42)
    q,k,v = [torch.randn(2, 3, 5, 4) for _ in range(3)]
    for causal in (False, True):
        actual = scaled_dot_product_attention(q,k,v,causal=causal)
        expected = F.scaled_dot_product_attention(q,k,v,is_causal=causal)
        torch.testing.assert_close(actual, expected)
