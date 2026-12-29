"""CPU regressions for optimizers that evaluate the same masked batch repeatedly."""

from unittest.mock import Mock

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


def regression():
    """A full batch with known optimum [2, -1] and initial MSE 2.5."""
    inputs = torch.eye(2, dtype=torch.float64)
    targets = inputs.new_tensor([[2.0], [-1.0]])
    model = nn.Linear(2, 1, bias=False).double()
    nn.init.zeros_(model.weight)
    selector = FeatureSelectionWrapper(model, feature_dim=2).double()
    return selector, inputs, targets


@pytest.mark.parametrize("line_search", [None, "strong_wolfe"])
def test_lbfgs_counts_batches_instead_of_closure_calls(line_search):
    """Only the loss before each step contributes to the epoch average."""
    selector, inputs, targets = regression()
    optimizer = torch.optim.LBFGS(
        selector.parameters(), max_iter=8, line_search_fn=line_search,
    )
    loss = Mock(wraps=nn.MSELoss())
    mean = selector.fit_weights([(inputs, targets)], loss, optimizer, train_epochs=2)

    assert loss.call_count > 2
    assert mean == pytest.approx(1.25)
    torch.testing.assert_close(selector(inputs), targets)


def test_lbfgs_preserves_mask_and_refreshes_only_after_the_epoch(monkeypatch):
    """Line search must not cause extra mask updates or fit a disabled input."""
    selector, inputs, targets = regression()
    selector.mask[1] = 0
    selector.mask_update_epochs = 1
    update = Mock()
    monkeypatch.setattr(selector, "update_mask", update)
    optimizer = torch.optim.LBFGS(selector.parameters(), line_search_fn="strong_wolfe")
    loss = nn.MSELoss()
    batches = [(inputs, targets)]

    mean = selector.fit_weights(batches, loss, optimizer, hessian_mode="diagonal")

    assert mean == pytest.approx(2.5)
    torch.testing.assert_close(selector(inputs), inputs.new_tensor([[2.0], [0.0]]))
    update.assert_called_once_with(batches, loss, hessian_mode="diagonal")


def test_lbfgs_checks_scalar_loss_before_any_update():
    """A non-scalar loss should fail without changing the weights."""
    selector, inputs, targets = regression()
    optimizer = torch.optim.LBFGS(selector.parameters())
    with pytest.raises(ValueError, match="loss_fn must return a scalar tensor"):
        selector.fit_weights([(inputs, targets)], nn.MSELoss(reduction="none"), optimizer)
    torch.testing.assert_close(selector(inputs), torch.zeros_like(targets))


def test_sgd_keeps_a_single_forward_per_step():
    """Ordinary optimizers still get a single evaluation and the original mean."""
    selector, inputs, targets = regression()
    optimizer = torch.optim.SGD(selector.parameters(), lr=0.5)
    loss = Mock(wraps=nn.MSELoss())
    mean = selector.fit_weights([(inputs, targets)], loss, optimizer, train_epochs=2)

    assert loss.call_count == 2
    assert mean == pytest.approx((2.5 + 0.625) / 2)
    torch.testing.assert_close(selector(inputs), 0.75 * targets)


@pytest.mark.parametrize("warmup", [False, True])
@pytest.mark.parametrize("line_search", [None, "strong_wolfe"])
def test_lbfgs_autocast_evaluates_each_trial_weight(warmup, line_search):
    """One full step should solve (w - 2)**2, even after no-grad inference."""
    layer = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(layer.weight)
    selector = FeatureSelectionWrapper(layer, feature_dim=1)
    inputs = torch.ones(8, 1)
    optimizer = torch.optim.LBFGS(selector.parameters(), max_iter=5, line_search_fn=line_search)
    seen = []

    def objective(predictions, targets):
        seen.append(predictions.dtype)
        return nn.functional.mse_loss(predictions, targets)

    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        if warmup:
            with torch.no_grad():
                selector(inputs)
        mean = selector.fit_weights([(inputs, 2 * inputs)], objective, optimizer)
        assert torch.is_autocast_cache_enabled()
        prediction = selector(inputs)

    assert mean == 4.0
    assert len(seen) > 1 and all(dtype == torch.bfloat16 for dtype in seen)
    assert layer.weight.item() == pytest.approx(2.0)
    torch.testing.assert_close(prediction.float(), 2 * inputs)
