"""Regression tests for AIFS Hessian batched-VJP fallback and option validation."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from kaiwu.torch_plugin import FeatureSelectionWrapper


def _finite_difference_hessian(
    wrapper: FeatureSelectionWrapper,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    loss_fn: nn.Module,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute reference mask gradient and Hessian via central finite differences."""
    wrapper.eval()
    base_mask = wrapper.mask.detach().clone().to(dtype=torch.float64)
    dim = wrapper.feature_dim

    def eval_loss(mask: torch.Tensor) -> float:
        with torch.no_grad():
            masked = wrapper.apply_mask(inputs, mask)
            return float(loss_fn(wrapper.model(masked), targets).item())

    grad = np.zeros(dim, dtype=np.float64)
    hess = np.zeros((dim, dim), dtype=np.float64)
    eye = torch.eye(dim, dtype=torch.float64)

    for i in range(dim):
        ei = eye[i] * eps
        grad[i] = (eval_loss(base_mask + ei) - eval_loss(base_mask - ei)) / (2.0 * eps)
        f0 = eval_loss(base_mask)
        hess[i, i] = (
            eval_loss(base_mask + ei) - 2.0 * f0 + eval_loss(base_mask - ei)
        ) / (eps * eps)
        for j in range(i + 1, dim):
            ej = eye[j] * eps
            val = (
                eval_loss(base_mask + ei + ej)
                - eval_loss(base_mask + ei - ej)
                - eval_loss(base_mask - ei + ej)
                + eval_loss(base_mask - ei - ej)
            ) / (4.0 * eps * eps)
            hess[i, j] = val
            hess[j, i] = val
    return grad, hess


class _NonVmapCubicFn(torch.autograd.Function):
    """Custom double-differentiable autograd.Function incompatible with vmap."""

    @staticmethod
    def forward(ctx, inputs: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(inputs)
        return inputs * inputs * inputs

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (inputs,) = ctx.saved_tensors
        # Calling detach() + scalar check triggers PyTorch vmap batching error.
        scale = 1.0 if float(grad_output.detach().abs().max()) < 1e9 else 0.5
        return grad_output * (3.0 * scale) * inputs * inputs


class _NonVmapCubicModel(nn.Module):
    """Small network using a custom autograd.Function without a vmap rule."""

    def __init__(self, dim: int = 5) -> None:
        super().__init__()
        self.fc = nn.Linear(dim, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc(_NonVmapCubicFn.apply(inputs))


@pytest.mark.parametrize(
    "num_groups,channels,chunk_size,hessian_mode",
    [
        (2, 6, 64, "full"),
        (2, 6, 1, "full"),
        (2, 4, 64, "full"),
        (1, 4, 2, "diagonal"),
        (4, 4, 64, "diagonal"),
    ],
)
def test_groupnorm_mlp_falls_back_to_exact_hessian(
    num_groups: int,
    channels: int,
    chunk_size: int,
    hessian_mode: str,
) -> None:
    """GroupNorm models must produce exact Hessians across chunk sizes and modes."""
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(5, channels),
        nn.GroupNorm(num_groups, channels),
        nn.Tanh(),
        nn.Linear(channels, 1),
    ).double()
    inputs = torch.randn(4, 5, dtype=torch.float64)
    targets = torch.randn(4, 1, dtype=torch.float64)
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=4, shuffle=False)
    loss_fn = nn.MSELoss()

    selector = FeatureSelectionWrapper(model, feature_dim=5, learnable_replacement=True)
    with torch.no_grad():
        selector.replacement.copy_(torch.linspace(-0.5, 0.5, 5))

    grad, hess = selector.compute_mask_derivatives(
        loader,
        loss_fn,
        hessian_mode=hessian_mode,
        hessian_chunk_size=chunk_size,
    )
    ref_grad, ref_hess = _finite_difference_hessian(selector, inputs, targets, loss_fn)
    expected_hess = np.diag(np.diag(ref_hess)) if hessian_mode == "diagonal" else ref_hess

    np.testing.assert_allclose(grad, ref_grad, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(hess, expected_hess, rtol=1e-4, atol=1e-5)
    assert selector.replacement.requires_grad


def test_groupnorm_conv2d_update_mask_and_fit_weights() -> None:
    """End-to-end mask update and weight training succeed on a GroupNorm CNN."""
    torch.manual_seed(3)
    model = nn.Sequential(
        nn.Conv2d(4, 6, kernel_size=3, padding=1),
        nn.GroupNorm(2, 6),
        nn.Tanh(),
        nn.Flatten(),
        nn.Linear(6 * 4 * 4, 1),
    ).double()
    inputs = torch.randn(3, 4, 4, 4, dtype=torch.float64)
    targets = torch.randn(3, 1, dtype=torch.float64)
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=3, shuffle=False)
    loss_fn = nn.MSELoss()

    selector = FeatureSelectionWrapper(
        model,
        feature_dim=4,
        input_feature_axis=1,
        cardinality_k=2,
        min_selected_features=1,
        max_selected_features=3,
        mask_update_epochs=1,
        solver="local_search",
    )
    grad, hess = selector.compute_mask_derivatives(loader, loss_fn, hessian_mode="full")
    ref_grad, ref_hess = _finite_difference_hessian(selector, inputs, targets, loss_fn)
    np.testing.assert_allclose(grad, ref_grad, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(hess, ref_hess, rtol=1e-4, atol=1e-5)

    optimizer = torch.optim.SGD(selector.parameters(), lr=0.01)
    mean_loss = selector.fit_weights(loader, loss_fn, optimizer, train_epochs=1)
    assert np.isfinite(mean_loss)
    assert 1 <= selector.num_selected() <= 3


def test_custom_non_vmap_autograd_function_matches_finite_differences() -> None:
    """Custom autograd.Function layers without vmap rules must keep working."""
    torch.manual_seed(7)
    model = _NonVmapCubicModel(dim=5).double()
    inputs = torch.randn(4, 5, dtype=torch.float64)
    targets = torch.randn(4, 1, dtype=torch.float64)
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=4, shuffle=False)
    loss_fn = nn.MSELoss()

    selector = FeatureSelectionWrapper(model, feature_dim=5, solver="local_search")
    grad, hess = selector.compute_mask_derivatives(
        loader, loss_fn, hessian_mode="full", hessian_chunk_size=64
    )
    ref_grad, ref_hess = _finite_difference_hessian(selector, inputs, targets, loss_fn)
    np.testing.assert_allclose(grad, ref_grad, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(hess, ref_hess, rtol=1e-4, atol=1e-5)

    mask = selector.update_mask(loader, loss_fn, hessian_chunk_size=2)
    assert mask.shape == (5,)
    assert np.all((mask == 0) | (mask == 1))


def test_vmap_compatible_model_keeps_batched_vjp_fast_path(monkeypatch) -> None:
    """Models compatible with is_grads_batched must stay on the chunked VJP path."""
    torch.manual_seed(11)
    model = nn.Sequential(nn.Linear(5, 6), nn.Tanh(), nn.Linear(6, 1))
    inputs = torch.randn(4, 5)
    targets = torch.randn(4, 1)
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=4, shuffle=False)
    selector = FeatureSelectionWrapper(model, feature_dim=5)

    batched_calls = 0
    sequential_calls = 0
    real_grad = torch.autograd.grad

    def spy_grad(*args, **kwargs):
        nonlocal batched_calls, sequential_calls
        if kwargs.get("is_grads_batched"):
            batched_calls += 1
        elif not kwargs.get("create_graph"):
            sequential_calls += 1
        return real_grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", spy_grad)
    selector.compute_mask_derivatives(
        loader, nn.MSELoss(), hessian_mode="full", hessian_chunk_size=2
    )
    assert batched_calls == 3  # ceil(5 / 2)
    assert sequential_calls == 0


def test_unimplemented_double_backward_surfaces_original_error() -> None:
    """When double-backward itself is unsupported, fallback must report the real error."""
    torch.manual_seed(13)

    class _GridSampleModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 2, kernel_size=3, padding=1)
            self.fc = nn.Linear(2 * 4 * 4, 1)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            grid = (
                torch.linspace(-1.0, 1.0, 4, device=inputs.device, dtype=inputs.dtype)
                .view(1, 1, 4, 1)
                .expand(inputs.size(0), 4, 4, 2)
            )
            sampled = F.grid_sample(
                torch.tanh(self.conv(inputs)), grid, align_corners=True
            )
            return self.fc(sampled.flatten(1))

    selector = FeatureSelectionWrapper(
        _GridSampleModel(), feature_dim=4, input_feature_axis=1
    )
    loader = DataLoader(
        TensorDataset(torch.randn(2, 4, 4, 4), torch.randn(2, 1)),
        batch_size=2,
        shuffle=False,
    )
    with pytest.raises(RuntimeError, match="grid_sampler_2d_backward"):
        selector.compute_mask_derivatives(loader, nn.MSELoss(), hessian_mode="full")


def test_update_options_reject_nonfinite_penalties_and_non_integer_caps() -> None:
    """Validate cardinality_penalty, max_support_changes, and hessian_chunk_size."""
    for bad_penalty in (float("nan"), float("inf"), float("-inf"), -0.5):
        with pytest.raises(ValueError, match="cardinality_penalty"):
            FeatureSelectionWrapper(
                nn.Identity(), feature_dim=3, cardinality_penalty=bad_penalty
            )

    for bad_cap in (True, False, 1.5, -1):
        with pytest.raises(ValueError, match="max_support_changes"):
            FeatureSelectionWrapper(
                nn.Identity(), feature_dim=3, max_support_changes=bad_cap
            )

    selector = FeatureSelectionWrapper(
        nn.Linear(3, 1),
        feature_dim=3,
        cardinality_penalty=0.0,
        max_support_changes=0,
    )
    loader = [(torch.randn(2, 3), torch.randn(2, 1))]
    for bad_chunk in (True, False, 1.5, 0, -2):
        with pytest.raises(ValueError, match="hessian_chunk_size"):
            selector.compute_mask_derivatives(
                loader, nn.MSELoss(), hessian_chunk_size=bad_chunk
            )
