"""AIFS derivative smoothing across failed mask updates."""

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper
from kaiwu.torch_plugin.optimization import plugin


def make_selector(decay):
    """Use two distinguishable features and a deterministic local solver."""
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, -2.0]]))
    return FeatureSelectionWrapper(
        model, 2, min_selected_features=1, max_selected_features=1, ema_decay=decay
    )


@pytest.mark.parametrize("mode,target", [("first_order", -0.5), ("diagonal", -1.5), ("full", -2.0)])
@pytest.mark.parametrize("decay", [0.5, None])
def test_retry_matches_uninterrupted_training(mode, target, decay):
    """A rejected solver option must not change which feature wins on retry."""
    inputs = torch.ones(1, 2)
    initial = [(inputs, torch.ones(1, 1))]
    batch = [(inputs, torch.tensor([[target]]))]
    reference = make_selector(decay)
    retried = make_selector(decay)
    for selector in (reference, retried):
        np.testing.assert_array_equal(selector.update_mask(initial, nn.MSELoss(), mode), [1, 0])

    retried.solver_kwargs["max_iter"] = 0
    with pytest.raises(ValueError, match="max_iter"):
        retried.update_mask(batch, nn.MSELoss(), mode)
    np.testing.assert_array_equal(retried.get_support(), [1, 0])
    del retried.solver_kwargs["max_iter"]

    expected = reference.update_mask(batch, nn.MSELoss(), mode)
    np.testing.assert_array_equal(expected, [1, 0] if decay else [0, 1])
    np.testing.assert_array_equal(retried.update_mask(batch, nn.MSELoss(), mode), expected)
    torch.testing.assert_close(retried(inputs), reference(inputs))


@pytest.mark.parametrize("warm", [False, True])
def test_failed_batches_do_not_contribute_to_next_qubo(monkeypatch, warm):
    """Compare both QUBO terms after solver and projection failures."""
    recorded = []
    failures = iter([RuntimeError("solver failed"), [1]])

    def solve(quadratic, linear, *_args, **_kwargs):
        recorded.append((quadratic.copy(), linear.copy()))
        outcome = next(failures, [1, 0])
        if isinstance(outcome, Exception):
            raise outcome
        return np.array(outcome)

    reference = make_selector(0.5)
    retried = make_selector(0.5)
    initial = [(torch.ones(1, 2), torch.ones(1, 1))]
    if warm:
        retried.update_mask(initial, nn.MSELoss())
        reference.update_mask(initial, nn.MSELoss())
    monkeypatch.setattr(plugin, "solve_qubo", solve)
    previous = retried.get_support().copy()
    failed = [(torch.tensor([[3.0, 4.0]]), torch.zeros(1, 1))]
    with pytest.raises(RuntimeError, match="solver failed"):
        retried.update_mask(failed, nn.MSELoss())
    with pytest.raises(ValueError, match="candidate_mask"):
        retried.update_mask(failed, nn.MSELoss())
    np.testing.assert_array_equal(retried.get_support(), previous)
    retried.update_mask(initial, nn.MSELoss())
    reference.update_mask(initial, nn.MSELoss())
    for actual, expected in zip(recorded[-2], recorded[-1]):
        np.testing.assert_allclose(actual, expected)


def test_retry_scheduled_mask_without_repeating_weight_step():
    """A failure at epoch end must allow retrying just the scheduled mask."""
    reference = make_selector(0.5)
    retried = make_selector(0.5)
    inputs = torch.ones(1, 2)
    initial = [(inputs, torch.ones(1, 1))]
    batch = [(inputs, torch.tensor([[-2.0]]))]
    loss = nn.MSELoss()
    for selector in (reference, retried):
        selector.mask_update_epochs = 1
        selector.update_mask(initial, loss)
    control = torch.optim.Adam(reference.parameters(), lr=0.01)
    optimizer = torch.optim.Adam(retried.parameters(), lr=0.01)
    reference.fit_weights(batch, loss, control)
    retried.solver_kwargs["max_iter"] = 0
    with pytest.raises(ValueError, match="max_iter"):
        retried.fit_weights(batch, loss, optimizer)
    torch.testing.assert_close(retried.model.state_dict(), reference.model.state_dict())
    del retried.solver_kwargs["max_iter"]
    retried.update_mask(batch, loss)
    np.testing.assert_array_equal(retried.get_support(), reference.get_support())
    for selector, opt in [(reference, control), (retried, optimizer)]:
        selector.fit_weights(initial, loss, opt)
    torch.testing.assert_close(retried.state_dict(), reference.state_dict())
    torch.testing.assert_close(optimizer.state_dict(), control.state_dict())
