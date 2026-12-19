"""Empty batches must be ignored by AIFS weight training and mask updates."""

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


def _selector(mask_update_epochs=None):
    """Build a deterministic selector with a fixed linear model."""
    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, -1.0]]))
        model.bias.copy_(torch.tensor([0.5]))
    selector = FeatureSelectionWrapper(
        model,
        feature_dim=2,
        mask_update_epochs=mask_update_epochs,
        solver="local_search",
    )
    return selector, model


def _batches():
    """Return two usable batches and an empty one with the same shapes."""
    generator = torch.Generator().manual_seed(11)
    first = (
        torch.randn(3, 2, generator=generator),
        torch.randn(3, 1, generator=generator),
    )
    second = (
        torch.randn(2, 2, generator=generator),
        torch.randn(2, 1, generator=generator),
    )
    empty = (torch.empty(0, 2), torch.empty(0, 1))
    return first, second, empty


def _fit(loader, mask_update_epochs=None):
    """Run one epoch of fit_weights and return loss, parameters and mask."""
    selector, model = _selector(mask_update_epochs)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.1)
    loss = selector.fit_weights(
        loader, nn.MSELoss(), optimizer, train_epochs=1
    )
    parameters = [p.detach().clone() for p in model.parameters()]
    return loss, parameters, selector.get_support()


def test_all_empty_loader_raises_before_optimizer_step():
    """An all-empty loader is rejected and weight decay never runs."""
    selector, model = _selector()
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.1)
    _, _, empty = _batches()

    with pytest.raises(ValueError, match="non-empty batches"):
        selector.fit_weights([empty, empty], nn.MSELoss(), optimizer)

    after = [p.detach().clone() for p in model.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def test_mixed_loader_with_empty_batch_matches_clean_loader():
    """An empty batch among usable ones does not change loss or parameters."""
    first, second, empty = _batches()

    clean_loss, clean_params, clean_mask = _fit([first, second])
    mixed_loss, mixed_params, mixed_mask = _fit([first, empty, second])

    assert np.isfinite(mixed_loss)
    assert mixed_loss == clean_loss
    assert all(torch.equal(a, b) for a, b in zip(clean_params, mixed_params))
    assert np.array_equal(clean_mask, mixed_mask)


def test_mask_update_ignores_empty_batches_and_rejects_all_empty():
    """update_mask skips empty batches and refuses a loader with only empties."""
    first, second, empty = _batches()
    selector, _ = _selector()

    with pytest.raises(ValueError, match="non-empty batches"):
        selector.update_mask([empty, empty], nn.MSELoss())

    clean = selector.compute_mask_derivatives([first, second], nn.MSELoss())
    mixed = selector.compute_mask_derivatives(
        [first, empty, second], nn.MSELoss()
    )
    for clean_array, mixed_array in zip(clean, mixed):
        assert np.isfinite(mixed_array).all()
        assert np.array_equal(clean_array, mixed_array)

    clean_mask = selector.update_mask([first, second], nn.MSELoss())
    mixed_mask = selector.update_mask([first, empty, second], nn.MSELoss())
    assert np.array_equal(clean_mask, mixed_mask)


def test_fit_weights_with_mask_update_matches_clean_loader():
    """Scheduled mask updates also ignore empty batches end to end."""
    first, second, empty = _batches()

    clean_loss, clean_params, clean_mask = _fit(
        [first, second], mask_update_epochs=1
    )
    mixed_loss, mixed_params, mixed_mask = _fit(
        [first, empty, second], mask_update_epochs=1
    )

    assert np.isfinite(mixed_loss)
    assert mixed_loss == clean_loss
    assert all(torch.equal(a, b) for a, b in zip(clean_params, mixed_params))
    assert np.array_equal(clean_mask, mixed_mask)
