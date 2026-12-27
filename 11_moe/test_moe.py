import torch
import pytest
from moe import build_moe

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Starter TODO: remove this marker after implementation")


@pytest.mark.parametrize("k", [1, 2, 4])
def test_sparse_output_and_dispatch(k):
    torch.manual_seed(42)
    model = build_moe(3, 8, n_experts=4, top_k=k)
    x = torch.randn(2, 5, 3)
    # Force a deterministic, non-uniform route; unused experts must be skipped.
    with torch.no_grad():
        model.router.weight.zero_()
        model.router.bias.copy_(torch.tensor([2., 1., 0., -1.]))
    calls = [0] * 4

    def count_tokens(i):
        def hook(module, args):
            calls[i] += args[0].shape[0]
        return hook

    hooks = [e.register_forward_pre_hook(count_tokens(i)) for i, e in enumerate(model.experts)]
    try:
        y, aux_loss, stats = model(x)
    finally:
        for hook in hooks:
            hook.remove()

    assert y.shape == x.shape
    assert calls == [10 if i < k else 0 for i in range(4)]
    counts = stats["expert_counts"]
    assert counts.dtype in (torch.int32, torch.int64)
    assert counts.tolist() == calls

    # Dense reference is acceptable in the test, not in the implementation.
    flat = x.reshape(-1, 3)
    p = model.router(flat).softmax(-1)
    weights, indices = p.topk(k, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True)
    gates = torch.zeros_like(p).scatter(1, indices, weights)
    outputs = torch.stack([e(flat) for e in model.experts], dim=1)
    expected = (outputs * gates.unsqueeze(-1)).sum(dim=1).reshape_as(x)
    torch.testing.assert_close(y, expected)
    expected_aux = 4 * ((counts / (10 * k)) * p.mean(0)).sum()
    assert aux_loss.ndim == 0
    torch.testing.assert_close(aux_loss, expected_aux)


def test_gradients():
    torch.manual_seed(7)
    model = build_moe(3, 8, n_experts=4, top_k=2)
    x = torch.randn(2, 5, 3, requires_grad=True)
    y, aux_loss, stats = model(x)
    (y.square().mean() + 0.01 * aux_loss).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    grad = model.router.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    for count, expert in zip(stats["expert_counts"], model.experts):
        if count > 0:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in expert.parameters())


def test_invalid_configuration_and_empty_input():
    with pytest.raises(ValueError):
        build_moe(3, 8, n_experts=4, top_k=0)
    with pytest.raises(ValueError):
        build_moe(3, 8, n_experts=4, top_k=5)
    model = build_moe(3, 8)
    with pytest.raises(ValueError):
        model(torch.empty(0, 5, 3))
