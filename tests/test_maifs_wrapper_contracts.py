"""Mathematical and boundary contract tests for ``FeatureSelectionWrapper``.

Every case runs purely on CPU with explicit ``torch.device("cpu")`` tensors,
closed-form linear/MSE derivative references, and monkeypatched solver stubs
where projection boundaries are exercised. The suite verifies initialization
bounds and defensive copies, multi-axis mask broadcasting, exact closed-form
mask gradients and full/diagonal Hessians, parameter/mode restoration across
exceptions, training-loop mask refresh scheduling, end-to-end local-search
feature selection, and cardinality projection rules.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from kaiwu.torch_plugin import FeatureSelectionWrapper
from kaiwu.torch_plugin.maifs import plugin as maifs_plugin

CPU_DEVICE = torch.device("cpu")


class _FixedLinearHead(nn.Module):
    """Linear projection ``x @ w`` with optional frozen parameters."""

    def __init__(self, weights: torch.Tensor, freeze_extra: bool = False) -> None:
        super().__init__()
        self.proj = nn.Parameter(weights.to(device=CPU_DEVICE).clone())
        self.extra_frozen = nn.Parameter(
            torch.zeros(1, dtype=weights.dtype, device=CPU_DEVICE),
            requires_grad=not freeze_extra,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project input features along the last dimension."""
        return x @ self.proj + self.extra_frozen * 0.0

    def weight_vector(self) -> torch.Tensor:
        """Return detached projection vector."""
        return self.proj.detach()


def _make_loader(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 2,
) -> DataLoader:
    """Build a deterministic non-shuffled DataLoader on CPU."""
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


def test_wrapper_default_mask_bounds_and_solver_kwargs_isolation() -> None:
    """Default bounds, initial all-ones mask buffer, and kwargs copying match contract."""
    expected_defaults: List[Tuple[int, Optional[int], int]] = [
        (1, None, 1),
        (3, None, 1),
        (5, None, 1),
        (10, None, 2),
        (10, 1, 1),
    ]
    for feat_dim, max_sel, exp_min in expected_defaults:
        kwargs_in: Dict[str, object] = {"max_iter": 50}
        selector = FeatureSelectionWrapper(
            nn.Identity(),
            feature_dim=feat_dim,
            max_selected_features=max_sel,
            solver_kwargs=kwargs_in,
        )
        kwargs_in["max_iter"] = 999
        assert selector.solver_kwargs == {"max_iter": 50}
        assert selector.min_selected_features == exp_min
        assert selector.max_selected_features == (feat_dim if max_sel is None else max_sel)
        assert selector.num_selected() == feat_dim
        assert selector.selected_indices().tolist() == list(range(feat_dim))
        assert np.array_equal(selector.get_support(), np.ones(feat_dim, dtype=bool))
        assert "mask" in dict(selector.named_buffers())
        assert "mask" not in dict(selector.named_parameters())


def test_apply_mask_broadcasts_across_1d_2d_3d_positive_and_negative_axes() -> None:
    """apply_mask and forward broadcast over arbitrary axes and match input dtype."""
    mask_vec = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32, device=CPU_DEVICE)

    # 1D input
    sel_1d = FeatureSelectionWrapper(nn.Identity(), feature_dim=3)
    out_1d = sel_1d.apply_mask(
        torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64, device=CPU_DEVICE),
        mask=mask_vec,
    )
    assert out_1d.dtype == torch.float64
    torch.testing.assert_close(
        out_1d, torch.tensor([2.0, 0.0, 4.0], dtype=torch.float64, device=CPU_DEVICE)
    )
    # Explicit mask override must not mutate stored self.mask.
    assert sel_1d.num_selected() == 3

    # 3D input with feature axis=1 and negative equivalent axis=-2
    x_3d = torch.arange(12, dtype=torch.float64, device=CPU_DEVICE).view(2, 3, 2) + 1.0
    for axis in (1, -2):
        sel_axis = FeatureSelectionWrapper(
            nn.Identity(), feature_dim=3, input_feature_axis=axis
        )
        with torch.no_grad():
            sel_axis.mask.copy_(mask_vec)
        out_3d = sel_axis(x_3d)
        assert out_3d.dtype == torch.float64
        torch.testing.assert_close(out_3d[:, 1, :], torch.zeros(2, 2, dtype=torch.float64))
        torch.testing.assert_close(out_3d[:, 0, :], x_3d[:, 0, :])
        torch.testing.assert_close(out_3d[:, 2, :], x_3d[:, 2, :])


def test_apply_mask_rejects_scalar_input_and_mismatched_axis_size() -> None:
    """0D scalar inputs and mismatched feature-axis sizes raise ValueError."""
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=4, input_feature_axis=-1)

    with pytest.raises(ValueError, match="at least one dimension"):
        selector.apply_mask(torch.tensor(1.0, device=CPU_DEVICE))

    with pytest.raises(ValueError, match="expected 4"):
        selector(torch.zeros(2, 3, dtype=torch.float32, device=CPU_DEVICE))


def test_compute_mask_derivatives_closed_form_gradient_and_hessian_modes() -> None:
    """compute_mask_derivatives matches analytical MSE gradient and full/diagonal Hessian."""
    weights = torch.tensor([2.0, -1.5, 0.5], dtype=torch.float64, device=CPU_DEVICE)
    head = _FixedLinearHead(weights)
    selector = FeatureSelectionWrapper(head, feature_dim=3)
    with torch.no_grad():
        selector.mask.copy_(torch.tensor([1.0, 0.5, 0.25], dtype=torch.float64))

    x = torch.tensor(
        [
            [1.0, -2.0, 0.5],
            [0.5, 1.5, -1.0],
            [-1.0, 0.5, 2.0],
            [2.0, -1.0, 1.5],
        ],
        dtype=torch.float64,
        device=CPU_DEVICE,
    )
    y = torch.tensor([0.5, -1.0, 2.0, 0.0], dtype=torch.float64, device=CPU_DEVICE)
    loader = _make_loader(x, y, batch_size=2)
    loss_fn = nn.MSELoss()

    grad_full, hess_full = selector.compute_mask_derivatives(loader, loss_fn, hessian_mode="full")
    grad_diag, hess_diag = selector.compute_mask_derivatives(
        loader, loss_fn, hessian_mode="diagonal"
    )

    # Analytical formulas for L(m) = (1/N) * sum_i ((x_i * m) @ w - y_i)^2:
    # g = (2/N) * sum_i r_i * (x_i * w),  H = (2/N) * sum_i (x_i * w)(x_i * w)^T
    mask_np = np.array([1.0, 0.5, 0.25], dtype=np.float64)
    xw = x.numpy() * weights.numpy()[None, :]
    residuals = xw @ mask_np - y.numpy()
    n_samples = float(x.shape[0])
    expected_grad = (2.0 / n_samples) * (residuals[:, None] * xw).sum(axis=0)
    expected_hess = (2.0 / n_samples) * (xw.T @ xw)

    np.testing.assert_allclose(grad_full, expected_grad, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(hess_full, expected_hess, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(hess_full, hess_full.T, rtol=1e-12, atol=1e-12)

    np.testing.assert_allclose(grad_diag, expected_grad, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(hess_diag, np.diag(np.diag(expected_hess)), rtol=1e-10, atol=1e-10)


def test_compute_mask_derivatives_zero_hessian_and_max_samples_truncation() -> None:
    """Linear loss yields exact zero Hessian and max_samples truncates batch count."""
    x = torch.tensor(
        [
            [1.0, 2.0, -1.0],
            [0.5, -1.0, 3.0],
            [10.0, 20.0, 30.0],
            [-5.0, 4.0, 2.0],
        ],
        dtype=torch.float64,
        device=CPU_DEVICE,
    )
    y = torch.zeros(4, dtype=torch.float64, device=CPU_DEVICE)
    loader = _make_loader(x, y, batch_size=2)

    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=3)
    grad, hess = selector.compute_mask_derivatives(
        loader,
        lambda pred, target: pred.sum() + target.sum() * 0.0,
        hessian_mode="full",
        max_samples=3,
    )

    expected_grad = x[:3].sum(dim=0).numpy()
    np.testing.assert_allclose(grad, expected_grad, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(hess, np.zeros((3, 3), dtype=np.float64))


@pytest.mark.parametrize("initial_training", [True, False])
def test_compute_mask_derivatives_restores_mode_and_requires_grad_on_error(
    initial_training: bool,
) -> None:
    """Training mode and per-parameter requires_grad are restored on success and error."""
    head = _FixedLinearHead(
        torch.tensor([1.0, -1.0, 0.5], dtype=torch.float32),
        freeze_extra=True,
    )
    selector = FeatureSelectionWrapper(head, feature_dim=3)
    selector.train(initial_training)

    x = torch.ones(2, 3, dtype=torch.float32, device=CPU_DEVICE)
    y = torch.zeros(2, dtype=torch.float32, device=CPU_DEVICE)
    loader = _make_loader(x, y, batch_size=2)

    selector.compute_mask_derivatives(loader, lambda p, t: (p - t).pow(2).mean())
    assert selector.training is initial_training
    assert head.proj.requires_grad is True
    assert head.extra_frozen.requires_grad is False

    def _failing_loss(_pred: torch.Tensor, _target: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("loss failure")

    with pytest.raises(RuntimeError, match="loss failure"):
        selector.compute_mask_derivatives(loader, _failing_loss)
    assert selector.training is initial_training
    assert head.proj.requires_grad is True
    assert head.extra_frozen.requires_grad is False


def test_compute_mask_derivatives_validates_mode_loader_and_scalar_loss() -> None:
    """Invalid hessian_mode, empty loader, and non-scalar losses raise ValueError."""
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=2)
    x = torch.ones(2, 2, dtype=torch.float32, device=CPU_DEVICE)
    y = torch.zeros(2, 2, dtype=torch.float32, device=CPU_DEVICE)
    loader = _make_loader(x, y, batch_size=2)

    with pytest.raises(ValueError, match="hessian_mode"):
        selector.compute_mask_derivatives(
            loader, lambda p, t: (p - t).mean(), hessian_mode="approx"
        )

    with pytest.raises(ValueError, match="no batches"):
        selector.compute_mask_derivatives([], lambda p, t: (p - t).mean())

    with pytest.raises(ValueError, match="scalar tensor"):
        selector.compute_mask_derivatives(loader, lambda p, t: p - t)


def test_fit_weights_trains_without_mask_mutation_and_honors_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fit_weights updates model weights and triggers update_mask on cumulative epochs."""
    x = torch.tensor(
        [[1.0, 2.0, -1.0], [2.0, -1.0, 0.5], [-1.0, 1.5, 2.0], [0.5, 0.5, -1.5]],
        dtype=torch.float32,
        device=CPU_DEVICE,
    )
    y = torch.tensor([[1.0], [-0.5], [2.0], [0.0]], dtype=torch.float32, device=CPU_DEVICE)
    loader = _make_loader(x, y, batch_size=2)

    # Without mask_update_epochs, mask stays untouched while weights update.
    sel_static = FeatureSelectionWrapper(
        nn.Linear(3, 1, bias=False, device=CPU_DEVICE),
        feature_dim=3,
        mask_update_epochs=None,
    )
    init_weight = sel_static.model.weight.detach().clone()
    opt_static = torch.optim.SGD(sel_static.model.parameters(), lr=0.1)
    mean_loss = sel_static.fit_weights(loader, nn.MSELoss(), opt_static, train_epochs=2)
    assert isinstance(mean_loss, float) and mean_loss >= 0.0
    assert not torch.equal(sel_static.model.weight.detach(), init_weight)
    assert sel_static.num_selected() == 3

    # With mask_update_epochs=2 across two train_epochs=1 calls, update_mask fires once.
    update_calls: List[int] = []
    sel_sched = FeatureSelectionWrapper(
        nn.Linear(3, 1, bias=False, device=CPU_DEVICE),
        feature_dim=3,
        mask_update_epochs=2,
    )
    monkeypatch.setattr(
        sel_sched,
        "update_mask",
        lambda *_args, **_kwargs: update_calls.append(1) or np.ones(3, dtype=int),
    )
    opt_sched = torch.optim.SGD(sel_sched.model.parameters(), lr=0.05)
    sel_sched.fit_weights(loader, nn.MSELoss(), opt_sched, train_epochs=1)
    assert not update_calls
    sel_sched.fit_weights(loader, nn.MSELoss(), opt_sched, train_epochs=1)
    assert len(update_calls) == 1

    # mask_update_epochs=0 disables periodic mask refresh.
    zero_calls: List[int] = []
    sel_zero = FeatureSelectionWrapper(
        nn.Linear(3, 1, bias=False, device=CPU_DEVICE),
        feature_dim=3,
        mask_update_epochs=0,
    )
    monkeypatch.setattr(
        sel_zero,
        "update_mask",
        lambda *_args, **_kwargs: zero_calls.append(1) or np.ones(3, dtype=int),
    )
    opt_zero = torch.optim.SGD(sel_zero.model.parameters(), lr=0.05)
    sel_zero.fit_weights(loader, nn.MSELoss(), opt_zero, train_epochs=2)
    assert not zero_calls


def test_fit_weights_rejects_empty_loader_zero_epochs_and_non_scalar_loss() -> None:
    """fit_weights validates non-empty batches, positive epoch count, and scalar loss."""
    selector = FeatureSelectionWrapper(nn.Linear(2, 1, device=CPU_DEVICE), feature_dim=2)
    optimizer = torch.optim.SGD(selector.model.parameters(), lr=0.1)
    x = torch.ones(2, 2, dtype=torch.float32, device=CPU_DEVICE)
    y = torch.zeros(2, 1, dtype=torch.float32, device=CPU_DEVICE)
    loader = _make_loader(x, y, batch_size=2)

    with pytest.raises(ValueError, match="no batches"):
        selector.fit_weights([], nn.MSELoss(), optimizer, train_epochs=1)

    with pytest.raises(ValueError, match="no batches"):
        selector.fit_weights(loader, nn.MSELoss(), optimizer, train_epochs=0)

    with pytest.raises(ValueError, match="scalar tensor"):
        selector.fit_weights(loader, lambda p, t: p - t, optimizer, train_epochs=1)


def test_update_mask_local_search_selects_informative_features_end_to_end() -> None:
    """End-to-end local_search update_mask keeps true features and returns a defensive copy."""
    # Exact signal depends only on features 0 and 2; features 1 and 3 carry zero signal.
    true_weights = torch.tensor([3.0, 0.0, -2.0, 0.0], dtype=torch.float64, device=CPU_DEVICE)
    head = _FixedLinearHead(true_weights)
    x = torch.tensor(
        [
            [1.0, 0.5, -1.0, 0.2],
            [-1.0, 0.2, 1.5, -0.4],
            [2.0, -0.7, 0.5, 0.8],
            [0.5, 1.0, -2.0, -0.3],
        ],
        dtype=torch.float64,
        device=CPU_DEVICE,
    )
    y = x @ true_weights
    loader = _make_loader(x, y, batch_size=2)

    selector = FeatureSelectionWrapper(
        head,
        feature_dim=4,
        lambda_reg=0.25,
        solver="local_search",
        solver_kwargs={"max_iter": 200},
    )
    selected = selector.update_mask(loader, nn.MSELoss())

    assert np.array_equal(selected, np.array([1, 0, 1, 0]))
    assert np.array_equal(selector.get_support(), np.array([True, False, True, False]))
    assert selector.selected_indices().tolist() == [0, 2]
    assert selector.num_selected() == 2

    # Mutating returned array must not mutate the wrapper's internal buffer.
    selected[:] = 0
    assert selector.num_selected() == 2


def test_update_mask_projection_prunes_excess_and_enforces_explicit_vs_implicit_min(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Projection prunes excess bits by QUBO score and distinguishes explicit vs implicit min."""
    true_weights = torch.tensor(
        [3.0, 0.2, 2.0, 0.1, 0.0, 0.0], dtype=torch.float64, device=CPU_DEVICE
    )
    head = _FixedLinearHead(true_weights)
    x = torch.eye(6, dtype=torch.float64, device=CPU_DEVICE)
    y = x @ torch.tensor([3.0, 0.0, 2.0, 0.0, 0.0, 0.0], dtype=torch.float64, device=CPU_DEVICE)
    loader = _make_loader(x, y, batch_size=6)

    # (a) Candidate has 4 ones while max_selected_features=2 -> keep strongest features {0, 2}.
    monkeypatch.setattr(
        maifs_plugin,
        "solve_qubo",
        lambda *_args, **_kwargs: np.array([1, 1, 1, 1, 0, 0], dtype=int),
    )
    sel_prune = FeatureSelectionWrapper(
        head, feature_dim=6, lambda_reg=0.05, max_selected_features=2
    )
    pruned = sel_prune.update_mask(loader, nn.MSELoss())
    assert pruned.sum() == 2
    assert np.array_equal(pruned, np.array([1, 0, 1, 0, 0, 0]))

    # (b) All-zero candidate is projected up to default min_selected_features=ceil(0.2*6)=2.
    monkeypatch.setattr(
        maifs_plugin,
        "solve_qubo",
        lambda *_args, **_kwargs: np.zeros(6, dtype=int),
    )
    sel_empty = FeatureSelectionWrapper(head, feature_dim=6, lambda_reg=0.05)
    filled = sel_empty.update_mask(loader, nn.MSELoss())
    assert filled.sum() == 2

    # (c) Single-bit candidate [1,0,0,0,0,0] stays at 1 when min_selected_features is implicit,
    #     but is lifted to 2 when min_selected_features=2 is explicitly requested.
    monkeypatch.setattr(
        maifs_plugin,
        "solve_qubo",
        lambda *_args, **_kwargs: np.array([1, 0, 0, 0, 0, 0], dtype=int),
    )
    sel_implicit = FeatureSelectionWrapper(head, feature_dim=6, lambda_reg=0.05)
    assert sel_implicit.update_mask(loader, nn.MSELoss()).sum() == 1

    sel_explicit = FeatureSelectionWrapper(
        head, feature_dim=6, lambda_reg=0.05, min_selected_features=2
    )
    assert sel_explicit.update_mask(loader, nn.MSELoss()).sum() == 2


@pytest.mark.parametrize(
    "bad_candidate",
    [
        np.array([1, 0, 1], dtype=int),
        np.array([1, 2, 0, 0], dtype=int),
        np.array([1, -1, 0, 0], dtype=int),
    ],
)
def test_update_mask_rejects_wrong_shape_and_non_binary_solver_outputs(
    monkeypatch: pytest.MonkeyPatch,
    bad_candidate: np.ndarray,
) -> None:
    """Malformed or non-binary solver outputs raise ValueError during mask projection."""
    x = torch.ones(2, 4, dtype=torch.float32, device=CPU_DEVICE)
    y = torch.zeros(2, 4, dtype=torch.float32, device=CPU_DEVICE)
    loader = _make_loader(x, y, batch_size=2)

    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=4)
    monkeypatch.setattr(maifs_plugin, "solve_qubo", lambda *_args, **_kwargs: bad_candidate)
    with pytest.raises(ValueError, match="candidate_mask"):
        selector.update_mask(loader, nn.MSELoss())
