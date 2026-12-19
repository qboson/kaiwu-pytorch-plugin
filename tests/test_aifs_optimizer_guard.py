"""Invalid AIFS batches must not reach the weight optimizer."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


@pytest.mark.parametrize("optimizer_type", [torch.optim.Adam, torch.optim.SGD])
@pytest.mark.parametrize("failure", ["loss", "rmse", "infinite_gradient"])
def test_failed_batch_preserves_optimizer_and_retry(optimizer_type, failure):
    """Keep a completed step and compare recovery to uninterrupted training."""
    x = torch.ones(1, 1)
    batch = [(x, torch.zeros_like(x))]

    def create():
        model = nn.Linear(1, 1, bias=False)
        nn.init.ones_(model.weight)
        wrapper = FeatureSelectionWrapper(model, 1)
        options = {"momentum": 0.9} if optimizer_type is torch.optim.SGD else {}
        return wrapper, optimizer_type(wrapper.parameters(), lr=0.1, **options)

    def invalid(prediction, target):
        error = prediction - target
        if failure == "loss":
            return error.mean() + float("inf")
        if failure == "rmse":
            return error.square().mean().sqrt()
        return error.sqrt().mean()

    wrapper, optimizer = create()
    reference, control = create()
    for selector, opt in [(wrapper, optimizer), (reference, control)]:
        assert selector.fit_weights(batch, nn.MSELoss(), opt) == 1.0

    with pytest.raises(FloatingPointError, match="loss" if failure == "loss" else "gradient"):
        wrapper.fit_weights([(x, wrapper(x).detach())], invalid, optimizer)
    torch.testing.assert_close(wrapper.state_dict(), reference.state_dict())
    torch.testing.assert_close(optimizer.state_dict(), control.state_dict())
    assert all(param.grad is None for param in wrapper.parameters())

    wrapper.fit_weights(batch, nn.MSELoss(), optimizer)
    reference.fit_weights(batch, nn.MSELoss(), control)
    torch.testing.assert_close(wrapper.state_dict(), reference.state_dict())
    torch.testing.assert_close(optimizer.state_dict(), control.state_dict())


def test_sparse_gradient_and_unused_parameter():
    """A sparse embedding can train without materializing unused gradients."""
    model = nn.Embedding(4, 1, sparse=True)
    nn.init.ones_(model.weight)
    wrapper = FeatureSelectionWrapper(model, 1)
    unused = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([unused, model.weight], lr=0.1)
    batch = [(torch.tensor([[1], [1]]), torch.zeros(2, 1, 1))]
    wrapper.fit_weights(batch, nn.MSELoss(), optimizer)
    assert unused.grad is None
    torch.testing.assert_close(model.weight[1], torch.tensor([0.8]))


def test_late_group_failure_keeps_prior_batch_and_mask_schedule(monkeypatch):
    """A bad bias gradient must not step the weight group or finish the epoch."""
    model = nn.Linear(1, 1)
    nn.init.ones_(model.weight)
    nn.init.zeros_(model.bias)
    wrapper = FeatureSelectionWrapper(model, 1, mask_update_epochs=1)
    optimizer = torch.optim.SGD(
        [{"params": [model.weight]}, {"params": [model.bias]}], lr=0.1, momentum=0.9
    )
    updates = []
    monkeypatch.setattr(wrapper, "update_mask", lambda *args, **kwargs: updates.append(1))
    x = torch.ones(1, 1)
    valid = (x, torch.zeros_like(x))

    def loss(prediction, target):
        mse = nn.functional.mse_loss(prediction, target)
        if target.item() == 1:
            # Only the second parameter group sees the singular derivative.
            return mse + (model.bias - model.bias.detach()).sqrt().sum()
        return mse

    with pytest.raises(FloatingPointError, match="gradient"):
        wrapper.fit_weights([valid, (x, x)], loss, optimizer)
    assert not updates
    torch.testing.assert_close(model.weight, torch.tensor([[0.8]]))
    torch.testing.assert_close(model.bias, torch.tensor([-0.2]))
    for param in model.parameters():
        assert param.grad is None
        momentum = optimizer.state[param]["momentum_buffer"]
        torch.testing.assert_close(momentum, torch.full_like(param, 2))

    wrapper.fit_weights([valid], loss, optimizer)
    assert updates == [1]
    torch.testing.assert_close(model.weight, torch.tensor([[0.5]]))
    torch.testing.assert_close(model.bias, torch.tensor([-0.5]))
