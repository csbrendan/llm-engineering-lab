import pytest

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Starter TODO: remove this marker after implementation")

import torch
from torch.utils.data import DataLoader, TensorDataset
from training import train_epoch

def test_training_reduces_loss():
    torch.manual_seed(42)
    x = torch.randn(128, 2)
    y = (x[:, 0] > 0).long()
    model = torch.nn.Linear(2, 2)
    loader = DataLoader(TensorDataset(x,y), batch_size=16)
    opt = torch.optim.SGD(model.parameters(), lr=.2)
    loss_fn = torch.nn.CrossEntropyLoss()
    first = train_epoch(model, loader, opt, loss_fn)
    last = first
    for _ in range(8):
        last = train_epoch(model, loader, opt, loss_fn)
    assert last < first
