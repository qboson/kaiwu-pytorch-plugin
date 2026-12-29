"""Tests for training FeatureSelectionWrapper from torch.inference_mode() batches."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


def _make_pair(learnable_replacement: bool):
    torch.manual_seed(0)
    model_ref = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    model_inf = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    model_inf.load_state_dict(model_ref.state_dict())

    wrapper_ref = FeatureSelectionWrapper(
        model_ref,
        feature_dim=4,
        cardinality_k=2,
        solver="local_search",
        solver_kwargs={"max_iter": 100},
        mask_update_epochs=1,
        learnable_replacement=learnable_replacement,
    )
    wrapper_inf = FeatureSelectionWrapper(
        model_inf,
        feature_dim=4,
        cardinality_k=2,
        solver="local_search",
        solver_kwargs={"max_iter": 100},
        mask_update_epochs=1,
        learnable_replacement=learnable_replacement,
    )
    return wrapper_ref, wrapper_inf


@pytest.mark.parametrize("learnable_replacement", [False, True])
def test_fit_weights_trains_and_updates_mask_on_inference_mode_batches(
    learnable_replacement,
):
    """fit_weights with inference-mode batches must match normal-tensor training exactly."""
    wrapper_ref, wrapper_inf = _make_pair(learnable_replacement)

    torch.manual_seed(123)
    with torch.inference_mode():
        x_inf = torch.randn(12, 4)
        y_inf = 2.0 * x_inf[:, :1] - 1.5 * x_inf[:, 1:2]
    x_ref = x_inf.clone()
    y_ref = y_inf.clone()

    opt_ref = torch.optim.SGD(wrapper_ref.parameters(), lr=0.05)
    opt_inf = torch.optim.SGD(wrapper_inf.parameters(), lr=0.05)

    loss_ref = wrapper_ref.fit_weights(
        [(x_ref, y_ref)], nn.MSELoss(), opt_ref, train_epochs=2
    )
    loss_inf = wrapper_inf.fit_weights(
        [(x_inf, y_inf)], nn.MSELoss(), opt_inf, train_epochs=2
    )

    assert loss_inf == pytest.approx(loss_ref)
    torch.testing.assert_close(wrapper_inf.mask, wrapper_ref.mask)
    for p_inf, p_ref in zip(wrapper_inf.parameters(), wrapper_ref.parameters()):
        torch.testing.assert_close(p_inf, p_ref)


def test_fit_weights_bce_loss_with_inference_mode_batches():
    """Classification losses saving targets for backward should succeed on inference batches."""
    torch.manual_seed(7)
    model = nn.Linear(4, 1)
    wrapper = FeatureSelectionWrapper(model, feature_dim=4, learnable_replacement=True)
    with torch.inference_mode():
        x_inf = torch.randn(8, 4)
        y_inf = torch.randint(0, 2, (8, 1)).float()

    optimizer = torch.optim.SGD(wrapper.parameters(), lr=0.1)
    loss = wrapper.fit_weights(
        [(x_inf, y_inf)], nn.BCEWithLogitsLoss(), optimizer, train_epochs=1
    )
    assert isinstance(loss, float) and loss > 0.0


def test_apply_mask_preserves_regular_input_grad_and_inference_eval():
    """Regular requires_grad=True inputs retain grad; inference_mode() eval stays no-grad."""
    torch.manual_seed(9)
    wrapper = FeatureSelectionWrapper(
        nn.Linear(4, 1), feature_dim=4, learnable_replacement=True
    )

    x_grad = torch.randn(3, 4, requires_grad=True)
    wrapper(x_grad).sum().backward()
    assert x_grad.grad is not None

    with torch.inference_mode():
        x_inf = torch.randn(3, 4)
        out_eval = wrapper(x_inf)
    assert not out_eval.requires_grad
