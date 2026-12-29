"""CPU regressions for optimizers that evaluate the same masked batch repeatedly."""

from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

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


def test_lbfgs_restarts_after_an_automatic_mask_change():
    """A refreshed mask gives a new objective even with the same full batch."""
    inputs = torch.tensor([[-3.0, 0.0], [-2.0, 1.0]])
    targets = torch.tensor([[0.0], [2.0]])
    layer = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(inputs.new_tensor([[-0.25, 0.25]]))
    selector = FeatureSelectionWrapper(
        layer, feature_dim=2, max_selected_features=1, mask_update_epochs=1,
    )
    optimizer = torch.optim.LBFGS(selector.parameters(), max_iter=1)
    optimizer.state[layer.weight]["tag"] = "keep"

    selector.fit_weights([(inputs, targets)], nn.MSELoss(), optimizer, train_epochs=2)

    # First step reaches (-5/12, 13/12). After pruning column zero,
    # loss is (w1 - 2)**2 / 2, so one fresh step solves it exactly.
    torch.testing.assert_close(selector.mask, torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(layer.weight, inputs.new_tensor([[-5 / 12, 2.0]]))
    torch.testing.assert_close(selector(inputs), targets)
    assert optimizer.state[layer.weight]["tag"] == "keep"
    assert optimizer.state[layer.weight]["func_evals"] == 2


def test_lbfgs_keeps_curvature_when_an_update_preserves_the_mask():
    """A second first step would stop at 2 instead of reaching the optimum 3."""
    layer = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(layer.weight)
    selector = FeatureSelectionWrapper(layer, feature_dim=1, mask_update_epochs=1)
    optimizer = torch.optim.LBFGS(selector.parameters(), max_iter=1)
    inputs = torch.ones(1, 1)

    selector.fit_weights([(inputs, 3 * inputs)], nn.MSELoss(), optimizer, train_epochs=2)

    torch.testing.assert_close(selector(inputs), 3 * inputs)


@torch.enable_grad()
def test_sgd_keeps_training_grad_mode_across_frozen_feature_batches():
    """A generator may suspend inside no_grad while a cached row trains normally."""
    layer = nn.Linear(2, 1, bias=False)
    nn.init.ones_(layer.weight)
    selector = FeatureSelectionWrapper(layer, feature_dim=2, mask_update_epochs=1)
    optimizer = torch.optim.SGD(selector.parameters(), lr=0.25)
    modes = []

    class Features:
        """Yield a cached row, then compute a second row without building a graph."""

        def __len__(self):
            return 2

        def __iter__(self):
            yield torch.tensor([[1.0, 0.0]]), torch.tensor([[2.0]])
            with torch.no_grad():
                source = torch.tensor([[0.0, 2.0]], requires_grad=True)
                modes.append(torch.is_grad_enabled())
                yield source / 2, torch.tensor([[0.0]])
                modes.append(torch.is_grad_enabled())

    stream = torch.utils.data.datapipes.iter.IterableWrapper(Features(), deepcopy=False)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, generator=torch.Generator())
    mean = selector.fit_weights(loader, nn.MSELoss(), optimizer)

    # Both pre-step errors have magnitude one. Only feature zero helps.
    assert mean == 1.0
    torch.testing.assert_close(layer.weight, torch.tensor([[1.5, 0.5]]))
    torch.testing.assert_close(selector.mask, torch.tensor([1.0, 0.0]))
    assert modes == [False, False] * 2
    assert torch.is_grad_enabled()


@torch.enable_grad()
def test_failed_batch_restores_caller_grad_mode():
    """The caller can retain a suspended generator while handling an error."""
    selector = FeatureSelectionWrapper(nn.Linear(1, 1), feature_dim=1)
    optimizer = torch.optim.SGD(selector.parameters(), lr=0.25)

    def batches():
        with torch.no_grad():
            yield torch.ones(1, 1), torch.zeros(1, 1)

    stream = batches()
    try:
        with pytest.raises(ValueError, match="loss_fn must return a scalar tensor"):
            selector.fit_weights(stream, nn.MSELoss(reduction="none"), optimizer)
        assert torch.is_grad_enabled()
    finally:
        stream.close()


@pytest.mark.parametrize("lr", [0.5, 1.0])
def test_line_search_updates_batch_norm_once_before_mask_selection(lr):
    """Different trial counts for the same solution must give the same mask."""
    norm = nn.BatchNorm1d(1, eps=1e-8, affine=False, momentum=0.5)
    head = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(head.weight)
    selector = FeatureSelectionWrapper(
        nn.Sequential(norm, head), feature_dim=1, mask_update_epochs=1,
        min_selected_features=0, lambda_reg=15 / 64,
    )
    optimizer = torch.optim.LBFGS(selector.parameters(), lr=lr, line_search_fn="strong_wolfe")
    inputs = torch.tensor([[-1.0], [1.0]])

    selector.fit_weights([(inputs, inputs / 2)], nn.MSELoss(), optimizer)

    # The unbiased batch variance is 2. One update gives (1 + 2) / 2.
    # Keeping costs (0.5 / sqrt(1.5) - 0.5)**2 + 15/64 < 1/4.
    assert head.weight.item() == pytest.approx(0.5)
    assert norm.num_batches_tracked.item() == 1
    assert norm.running_var.item() == pytest.approx(1.5)
    assert norm.track_running_stats
    assert selector.mask.item() == 1


def test_failed_lbfgs_trial_restores_batch_norm_tracking():
    """The next batch must still be able to update the running statistics."""
    norm = nn.BatchNorm1d(1)
    selector = FeatureSelectionWrapper(norm, feature_dim=1)
    optimizer = torch.optim.LBFGS(selector.parameters(), line_search_fn="strong_wolfe")
    inputs = torch.tensor([[-1.0], [1.0]])
    loss = Mock(side_effect=[norm.weight.sum(), ValueError("invalid trial")])

    with pytest.raises(ValueError, match="invalid trial"):
        selector.fit_weights([(inputs, inputs)], loss, optimizer)
    assert norm.track_running_stats
    assert norm.num_batches_tracked.item() == 1
    selector(inputs)
    assert norm.num_batches_tracked.item() == 2


@pytest.mark.parametrize("lr", [0.5, 1.0])
def test_instance_norm_trials_keep_the_informative_signal(lr):
    """The two signals have opposite offsets and the same within-row variance."""
    inputs = torch.tensor([[[-0.75, -0.25]], [[0.25, 0.75]]])
    targets = torch.tensor([[[-0.5, 0.5]], [[-0.5, 0.5]]])
    norm = nn.InstanceNorm1d(1, momentum=0.5, eps=1e-8, track_running_stats=True)
    head = nn.Conv1d(1, 1, 1, bias=False)
    nn.init.zeros_(head.weight)
    selector = FeatureSelectionWrapper(
        nn.Sequential(norm, head), feature_dim=1, input_feature_axis=1,
        min_selected_features=0, mask_update_epochs=1,
    )
    optimizer = torch.optim.LBFGS(selector.parameters(), lr=lr, line_search_fn="strong_wolfe")
    selector.fit_weights([(inputs, targets)], nn.MSELoss(), optimizer)

    # One update gives variance (1 + 1/8) / 2. Keeping costs 2/9, dropping 1/4.
    assert head.weight.item() == pytest.approx(0.5)
    assert norm.momentum == 0.5
    assert norm.running_var.item() == pytest.approx(9 / 16)
    assert selector.mask.item() == 1
    selector.eval()
    torch.testing.assert_close(selector(targets / 2), targets / 3)



def test_failed_trial_restores_instance_norm_buffers():
    """Discard changes to InstanceNorm's trial buffers even when the loss raises."""
    norm = nn.InstanceNorm1d(1, affine=True, track_running_stats=True, momentum=0.5)
    selector = FeatureSelectionWrapper(norm, feature_dim=1, input_feature_axis=1)
    optimizer = torch.optim.LBFGS(selector.parameters(), line_search_fn="strong_wolfe")
    inputs = torch.tensor([[[-1.0, 1.0]]])
    mean, variance = norm.running_mean, norm.running_var
    loss = Mock(side_effect=[norm.weight.sum(), ValueError("invalid trial")])

    with pytest.raises(ValueError, match="invalid trial"):
        selector.fit_weights([(inputs, inputs)], loss, optimizer)
    assert norm.track_running_stats
    assert norm.running_mean is mean
    assert norm.running_var is variance
    assert variance.item() == pytest.approx(1.5)


class CheckpointedPredictor(nn.Module):
    """Recompute normalization during the backward pass."""

    def __init__(self, norm, head):
        super().__init__()
        self.layers = nn.Sequential(norm, head)

    def forward(self, inputs):
        """Use non-reentrant checkpointing for higher-order mask derivatives."""
        return checkpoint(self.layers, inputs, use_reentrant=False)


@pytest.mark.parametrize("per_instance", [False, True])
def test_checkpoint_replay_does_not_remove_the_signal(per_instance):
    """Only the first forward should update statistics, even with a single evaluation."""
    if per_instance:
        inputs = torch.tensor([[[-0.75, -0.25]], [[0.25, 0.75]]])
        targets = torch.tensor([[[-0.5, 0.5]], [[-0.5, 0.5]]])
        norm = nn.InstanceNorm1d(1, momentum=0.5, eps=1e-8, affine=True, track_running_stats=True)
        head = nn.Conv1d(1, 1, 1, bias=False)
    else:
        inputs = torch.tensor([[-1.0], [1.0]])
        targets = inputs / 2
        norm = nn.BatchNorm1d(1, momentum=0.5, eps=1e-8)
        head = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(head.weight)
    selector = FeatureSelectionWrapper(
        CheckpointedPredictor(norm, head), feature_dim=1, input_feature_axis=1,
        min_selected_features=0, mask_update_epochs=1, lambda_reg=0 if per_instance else 0.24,
    )
    optimizer = torch.optim.LBFGS(selector.parameters(), lr=0.5, max_iter=1)
    selector.fit_weights([(inputs, targets)], nn.MSELoss(), optimizer)

    # With one variance update both evaluation losses including penalty
    # are below 1/4. Replaying the update pushes both above 1/4.
    assert head.weight.item() == pytest.approx(0.5)
    assert norm.running_var.item() == pytest.approx(9 / 16 if per_instance else 1.5)
    assert selector.mask.item() == 1
    if not per_instance:
        assert norm.num_batches_tracked.item() == 1
