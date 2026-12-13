"""License-free QPrune objective, calibration, selection and compression tests."""

import importlib
from contextlib import contextmanager
from itertools import combinations, product
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.utils import parametrize

import kaiwu.torch_plugin as plugin
from kaiwu.torch_plugin import IsingStructuredPruner, QPruneConfig, QPruneResult, qprune
from kaiwu.torch_plugin._kaiwu_compat import qubo_matrix_to_ising_matrix
from test_qdeq import LocalSearchSampler


@pytest.fixture(autouse=True)
def live_plugin_names():
    """Rebind the imported plugin names before each test.

    Other test modules delete ``kaiwu.torch_plugin*`` from ``sys.modules`` while
    they are collected, so names bound when this module is imported can belong
    to a stale generation once a test runs in the full suite.
    """
    global plugin, QPruneConfig, QPruneResult, IsingStructuredPruner, qprune
    plugin = importlib.import_module("kaiwu.torch_plugin")
    QPruneConfig, QPruneResult = plugin.QPruneConfig, plugin.QPruneResult
    IsingStructuredPruner, qprune = plugin.IsingStructuredPruner, plugin.qprune


def pruning_energy(bits, saliency, redundancy, config, budget):
    """Evaluate the scalar polynomial independently of its matrix encoding."""
    kept = np.flatnonzero(bits)
    return (-sum(saliency[i] for i in kept)
            + config.redundancy_weight * sum(redundancy[i, j] for i, j in combinations(kept, 2))
            + config.cardinality_penalty * (len(kept) - budget) ** 2)


def test_public_api_and_defaults():
    assert {"QPruneConfig", "IsingStructuredPruner", "QPruneResult"} <= set(plugin.__all__)
    with pytest.raises(ValueError, match="sampler"):
        IsingStructuredPruner()
    config = QPruneConfig()
    assert (config.keep_ratio, config.num_keep, config.max_qubo_vars) == (.5, None, 64)
    assert config.enforce_exact_cardinality and config.use_ising
    assert (config.saliency_metric, config.redundancy_metric) == ("activation_norm", "activation_corr")
    assert (config.redundancy_weight, config.cardinality_penalty) == (.5, 4.)


@pytest.mark.parametrize("options", [
    {"keep_ratio": 0}, {"keep_ratio": 1}, {"keep_ratio": "0.5"}, {"keep_ratio": np.nan},
    {"num_keep": 0}, {"num_keep": 1.5}, {"num_keep": True}, {"saliency_metric": "l0"},
    {"redundancy_metric": None}, {"redundancy_weight": -.1}, {"redundancy_weight": np.inf},
    {"cardinality_penalty": -1}, {"cardinality_penalty": np.nan}, {"max_qubo_vars": 1},
    {"max_qubo_vars": 4.5}, {"enforce_exact_cardinality": 1}, {"use_ising": "false"},
])
def test_invalid_config(options):
    with pytest.raises(ValueError):
        QPruneConfig(**options)


def test_config_normalizes_numpy_integer_counts():
    config = QPruneConfig(num_keep=np.uint8(2), max_qubo_vars=np.int64(3))
    assert type(config.num_keep) is int and config.num_keep == 2
    assert type(config.max_qubo_vars) is int and config.max_qubo_vars == 3


def test_numpy_integer_budget_matches_python_int():
    scores = np.array([.9, .8, .7, .3])
    pairs = np.full((4, 4), .6)
    np.fill_diagonal(pairs, 0)
    sampler = Mock()
    sampler.solve.return_value = [1, -1, -1, -1, 1]
    pruner = IsingStructuredPruner(sampler)
    expected_qubo = pruner.build_qubo_matrix(scores, pairs, 2)
    actual_qubo = pruner.build_qubo_matrix(scores, pairs, np.uint8(2))
    assert actual_qubo.tobytes() == expected_qubo.tobytes()
    expected = pruner.select_units(scores, pairs, 2)
    actual = pruner.select_units(scores, pairs, np.uint8(2))
    assert torch.equal(actual.keep_mask, expected.keep_mask)
    assert actual.qubo_energy == expected.qubo_energy
    assert actual.raw_cardinality_violation == expected.raw_cardinality_violation == 1


@pytest.mark.parametrize("width,budget,alpha,penalty", [(3, 1, 0, 0), (6, 4, .7, 1.25),
                                                        (10, 3, 1.75, 3)])
def test_all_binary_states_and_both_ising_gauges(width, budget, alpha, penalty):
    rng = np.random.default_rng(139)
    scores = rng.random(width)
    pairs = np.triu(rng.random((width, width)), 1)
    pairs += pairs.T
    config = QPruneConfig(redundancy_weight=alpha, cardinality_penalty=penalty)
    sampler = Mock()
    pruner = IsingStructuredPruner(sampler, config)
    qubo = pruner.build_qubo_matrix(scores, pairs, budget)
    ising, bias = qubo_matrix_to_ising_matrix(qubo)
    bits = np.array(list(product((0, 1), repeat=width)))
    spins = np.column_stack((2 * bits - 1, np.ones(len(bits))))
    expected = [pruning_energy(row, scores, pairs, config, budget) for row in bits]
    constant = penalty * budget ** 2
    np.testing.assert_allclose(((bits @ qubo) * bits).sum(1) + constant, expected, atol=1e-12)
    for rows in (spins, -spins):
        energies = bias - ((rows @ ising) * rows).sum(1) + constant
        np.testing.assert_allclose(energies, expected, atol=1e-12)
    # An oracle returns all rows, including negative auxiliary spins, worst first.
    sampler.solve.return_value = -spins[np.argsort(expected)[::-1]]
    result = pruner.select_units(scores, pairs, budget)
    np.testing.assert_allclose(sampler.solve.call_args.args[0], ising)
    if penalty:
        assert result.qubo_energy == pytest.approx(min(expected))
        assert result.raw_cardinality_violation == 0


def test_duplicate_neurons_reconstruct_a_larger_held_out_subspace():
    layer = nn.Linear(2, 4, bias=False).double()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[2, 0], [2, 0], [0, 1.5], [0, .5]]))
    calibration = torch.cat((torch.eye(2), -torch.eye(2))).double()
    held_out = torch.tensor(list(product((-1., 1.), repeat=2)), dtype=torch.float64)
    pruner = IsingStructuredPruner(LocalSearchSampler(restarts=32))
    scores, pairs = pruner.compute_layer_statistics(layer, layer, calibration)
    coupled = pruner.select_units(scores, pairs, 2, "features")
    greedy = IsingStructuredPruner(config=QPruneConfig(use_ising=False)).select_units(
        scores, pairs, 2)

    def coverage(result):
        # Fit a linear reconstruction on calibration activations, score unseen inputs.
        train = layer(calibration)[:, result.kept_indices]
        decoder = torch.linalg.pinv(train) @ calibration
        estimate = layer(held_out)[:, result.kept_indices] @ decoder
        return (1 - (estimate - held_out).square().sum() / held_out.square().sum()).item()

    assert isinstance(coupled, QPruneResult) and coupled.layer_name == "features"
    assert greedy.kept_indices == [0, 1] and greedy.solver_time_s == 0
    assert coupled.kept_indices in ([0, 2], [1, 2]) and coupled.solver_time_s > 0
    assert coupled.mean_kept_redundancy == 0 < greedy.mean_kept_redundancy
    assert greedy.mean_kept_redundancy == pytest.approx(1., abs=1e-15)
    assert coverage(coupled) == pytest.approx(1.)
    assert coverage(greedy) == pytest.approx(.5)
    assert coverage(coupled) > coverage(greedy)


@pytest.mark.parametrize("metric", ["l1_weight", "l2_weight", "activation_norm", "taylor_first_order"])
@pytest.mark.parametrize("convolution", [False, True])
def test_calibration_against_direct_statistics(metric, convolution):
    layer = (nn.Conv2d(2, 4, 1) if convolution else nn.Linear(2, 4)).double()
    with torch.no_grad():
        weights = torch.tensor([[2., -1.], [-1., .5], [3., 0.], [0., 0.]]).double()
        layer.weight.copy_(weights.reshape_as(layer.weight))
        layer.bias.copy_(torch.tensor([0., 1., -1., 4.]))
    # A longer final axis on Linear and spatial axes on Conv2d exercise channel indexing.
    inputs = torch.arange(20).double().reshape(5, 2, 2) % 7 - 2
    if convolution:
        inputs = inputs.movedim(-1, 1).unsqueeze(-1)
    output = layer(inputs).detach().movedim(1 if convolution else -1, -1).reshape(-1, 4)
    loss_fn = lambda prediction: prediction.square().sum()
    expected = {
        "l1_weight": weights.abs().sum(1),
        "l2_weight": weights.norm(dim=1),
        "activation_norm": output.norm(dim=0),
        "taylor_first_order": (2 * output.square()).sum(0),
    }[metric].numpy()
    # NumPy's Pearson coefficient is undefined for the fourth, constant output.
    pairs = np.zeros((4, 4))
    pairs[:3, :3] = np.abs(np.corrcoef(output[:, :3].T.numpy()))
    np.fill_diagonal(pairs, 0)
    layer.weight.grad = torch.ones_like(layer.weight)
    pruner = IsingStructuredPruner(config=QPruneConfig(saliency_metric=metric, use_ising=False))
    with torch.no_grad():
        scores, redundancy = pruner.compute_layer_statistics(
            layer, layer, [inputs[:2], inputs[2:]], loss_fn)
    np.testing.assert_allclose(scores, expected / expected.max())
    np.testing.assert_allclose(redundancy, pairs, atol=1e-12)
    assert torch.equal(layer.weight.grad, torch.ones_like(layer.weight))
    assert layer.bias.grad is None
    assert not layer._forward_hooks and not layer._backward_hooks


@pytest.mark.parametrize("metric", ["l1_weight", "l2_weight"])
def test_weight_only_prune_layer_and_one_shot_mask(metric):
    layer = nn.Linear(2, 4)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0., 0.], [2., 0.], [-1., 0.], [0., 4.]]))
        layer.bias.fill_(2)
    def unexpected_forward(*_args):
        pytest.fail("weight-only selection invoked the model")
    layer.register_forward_pre_hook(unexpected_forward)
    config = QPruneConfig(num_keep=2, keep_ratio=.9, saliency_metric=metric,
                          redundancy_metric="weight_cosine", use_ising=False)
    pruner = IsingStructuredPruner(config=config)
    scores, pairs = pruner.compute_layer_statistics(layer, layer)
    np.testing.assert_array_equal(scores, [0., .5, .25, 1.])
    expected = np.zeros((4, 4))
    expected[1, 2] = expected[2, 1] = 1.
    np.testing.assert_array_equal(pairs, expected)
    original = layer.weight.detach().clone()
    result = pruner.prune_layer(layer, layer, layer_name="linear")
    assert result.kept_indices == [1, 3] and result.pruned_indices == [0, 2]
    assert result.layer_name == "linear" and result.keep_mask.dtype == torch.bool
    assert torch.equal(layer.weight[result.keep_mask], original[result.keep_mask])
    assert torch.count_nonzero(layer.weight[~result.keep_mask]) == 0
    assert layer.bias.tolist() == [0., 2., 0., 2.]


def test_taylor_frozen_producer_and_inplace_relu():
    layer = nn.Linear(2, 2, bias=False).double().requires_grad_(False)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(2))
    model = nn.Sequential(layer, nn.ReLU(inplace=True))
    inputs = torch.tensor([[2., -3.], [-5., 1.]], dtype=torch.float64)
    pruner = IsingStructuredPruner(config=QPruneConfig(
        saliency_metric="taylor_first_order", use_ising=False))
    scores, _ = pruner.compute_layer_statistics(model, layer, inputs, torch.sum)
    np.testing.assert_allclose(scores, [1., .5])


def test_taylor_ignores_none_gradient():
    class StopGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor):
            return tensor.clone()

        @staticmethod
        def backward(ctx, gradient):
            return None

    layer = nn.Linear(2, 2)
    pruner = IsingStructuredPruner(config=QPruneConfig(
        saliency_metric="taylor_first_order", use_ising=False))
    scores, _ = pruner.compute_layer_statistics(
        layer, layer, torch.ones(2, 2), lambda prediction: StopGradient.apply(prediction).sum())
    np.testing.assert_array_equal(scores, np.zeros(2))


def test_taylor_rejects_detached_loss():
    layer = nn.Linear(2, 2)
    pruner = IsingStructuredPruner(config=QPruneConfig(
        saliency_metric="taylor_first_order", use_ising=False))
    with pytest.raises(ValueError, match="taylor_first_order loss must require gradients"):
        pruner.compute_layer_statistics(
            layer, layer, torch.ones(2, 2), lambda prediction: prediction.sum().detach())


def test_taylor_shared_producer_and_inplace_relu():
    class SharedLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(2, 2, bias=False, dtype=torch.float64)
            with torch.no_grad():
                self.layer.weight.copy_(torch.eye(2, dtype=torch.float64))

        def forward(self, inputs):
            first = self.layer(inputs).relu_()
            return self.layer(first - inputs.new_tensor([1., .75])).relu_()

    model = SharedLayer()
    inputs = torch.tensor([[2., -3.], [-5., 1.]], dtype=torch.float64)
    pruner = IsingStructuredPruner(config=QPruneConfig(
        saliency_metric="taylor_first_order", use_ising=False))
    scores, _ = pruner.compute_layer_statistics(model, model.layer, inputs, torch.sum)
    # The positive paths contribute [2, 1] on the first call and [1, .25] on the second.
    np.testing.assert_array_equal(scores, [1., 5 / 12])


def test_constant_decimal_channels_have_zero_redundancy_across_batches():
    layer = nn.Linear(1, 2).double()
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.fill_(.1)
    pruner = IsingStructuredPruner(config=QPruneConfig(use_ising=False))
    inputs = torch.ones(5, 1, dtype=torch.float64)
    scores, pairs = pruner.compute_layer_statistics(layer, layer, [inputs[:3], inputs[3:]])
    np.testing.assert_array_equal(scores, np.ones(2))
    np.testing.assert_array_equal(pairs, np.zeros((2, 2)))


def test_large_offset_correlation_is_invariant_to_batching():
    layer = nn.Linear(2, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(2, dtype=torch.float64))
    inputs = 1e16 + torch.tensor([[0, 0], [2, 2], [2, 0], [4, 2]], dtype=torch.float64)
    pruner = IsingStructuredPruner(config=QPruneConfig(use_ising=False))
    correlations = []
    for batch_size in (4, 2, 1):
        batches = (batch for batch in inputs.split(batch_size))
        _, pairs = pruner.compute_layer_statistics(layer, layer, batches)
        correlations.append(pairs[0, 1])
    np.testing.assert_allclose(correlations, np.sqrt(.5), atol=1e-12, rtol=0)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("weight_only", [False, True])
def test_complex_layers_are_rejected(dtype, weight_only):
    layer = nn.Linear(2, 3, dtype=dtype)
    config = QPruneConfig(use_ising=False)
    if weight_only:
        config = QPruneConfig(use_ising=False, saliency_metric="l1_weight",
                              redundancy_metric="weight_cosine")
    pruner = IsingStructuredPruner(config=config)
    inputs = torch.ones(2, 2, dtype=dtype)
    for operation in (pruner.compute_layer_statistics, pruner.prune_layer):
        with pytest.raises(ValueError, match="complex-valued tensors are not supported"):
            operation(layer, layer, inputs)


def test_complex_activations_from_real_layer_are_rejected():
    layer = nn.Linear(2, 3)
    pruner = IsingStructuredPruner(config=QPruneConfig(use_ising=False))
    handle = layer.register_forward_hook(lambda _module, _args, out: out * 1j)
    try:
        with pytest.raises(ValueError, match="complex-valued tensors are not supported"):
            pruner.compute_layer_statistics(layer, layer, torch.ones(2, 2))
    finally:
        handle.remove()


def test_grouped_weight_cosine_compares_filters_on_their_actual_input_channels():
    layer = nn.Conv2d(2, 4, 1, groups=2, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.)
    config = QPruneConfig(keep_ratio=.75, saliency_metric="l1_weight",
                          redundancy_metric="weight_cosine", use_ising=False)
    pruner = IsingStructuredPruner(config=config)
    _, pairs = pruner.compute_layer_statistics(layer, layer)
    expected = np.zeros((4, 4))
    expected[0, 1] = expected[1, 0] = expected[2, 3] = expected[3, 2] = 1.
    np.testing.assert_array_equal(pairs, expected)
    result = pruner.prune_layer(layer, layer)
    assert result.kept_indices == [0, 1, 2]


def test_loss_failure_removes_tensor_and_module_hooks_and_restores_modes():
    layer = nn.Linear(2, 4)
    norm = nn.BatchNorm1d(4)
    model = nn.Sequential(layer, norm, nn.Dropout()).train()
    model[-1].eval()
    outputs = []
    # Capture the original output before the pruner observes it.
    witness = layer.register_forward_hook(lambda _module, _args, out: outputs.append(out))
    pruner = IsingStructuredPruner(config=QPruneConfig(
        saliency_metric="taylor_first_order", use_ising=False))

    def fail(_prediction):
        assert not any(module.training for module in model.modules())
        raise RuntimeError("calibration loss failed")

    try:
        with pytest.raises(RuntimeError, match="calibration loss failed"):
            pruner.prune_layer(model, layer, [torch.ones(3, 2)], fail)
        assert list(layer._forward_hooks) == [witness.id]
        assert not outputs[0]._backward_hooks and not layer._backward_hooks
        assert [m.training for m in model.modules()] == [True, True, True, False]
        assert norm.num_batches_tracked == 0
    finally:
        witness.remove()
    assert not layer._forward_hooks


@pytest.mark.parametrize("width,budget,limit", [(137, 67, 64), (10, 1, 3), (10, 9, 3)])
def test_wide_blocks_stratification_exact_budgets_and_global_energy(width, budget, limit):
    scores = np.random.default_rng(4).permutation(np.linspace(.1, 1., width))
    pairs = np.full((width, width), .6)
    np.fill_diagonal(pairs, 0.)
    config = QPruneConfig(max_qubo_vars=limit)
    sampler = Mock(wraps=LocalSearchSampler())
    result = IsingStructuredPruner(sampler, config).select_units(scores, pairs, budget)
    order = np.argsort(-scores)
    blocks = (width + limit - 1) // limit
    sizes = []
    for index in range(blocks):
        block = order[index::blocks]
        kept = budget // blocks + int(index < budget % blocks)
        assert int(result.keep_mask[block].sum()) == kept
        if 0 < kept < len(block):
            sizes.append(len(block) + 1)
    assert [call.args[0].shape for call in sampler.solve.call_args_list] == [(s, s) for s in sizes]
    assert max(sizes) <= limit + 1
    assert len(result.kept_indices) == budget
    assert result.mean_kept_redundancy == pytest.approx(.6 if budget > 1 else 0.)
    assert result.qubo_energy == pytest.approx(pruning_energy(result.keep_mask, scores, pairs,
                                                               config, budget))


@pytest.mark.parametrize("start", [0, 1])
@pytest.mark.parametrize("enforce", [True, False])
def test_repair_chooses_minimum_energy_marginals_and_records_raw_counts(start, enforce, monkeypatch):
    scores = np.array([.9, .8, .7, .3, .2])
    pairs = np.zeros((5, 5))
    pairs[0, 1] = pairs[1, 0] = 1
    config = QPruneConfig(enforce_exact_cardinality=enforce, redundancy_weight=.8)
    seen = []

    @contextmanager
    def caller(source):
        seen.append(source)
        yield
        seen.pop()

    def solve(matrix):
        assert seen == ["qprune"]
        return np.r_[np.full(len(matrix) - 1, 1 - 2 * start), -1]

    monkeypatch.setattr(qprune, "kpp_caller_context", caller)
    pruner = IsingStructuredPruner(Mock(solve=solve), config)
    result = pruner.select_units(scores, pairs, 2)
    expected = np.full(5, start)
    assert result.raw_cardinality_violation == abs(sum(expected) - 2)
    while enforce and sum(expected) != 2:
        candidates = []
        for index in np.flatnonzero(expected == start):
            changed = expected.copy()
            changed[index] ^= 1
            candidates.append(changed)
        expected = min(candidates, key=lambda bits: pruning_energy(bits, scores, pairs, config, 2))
    np.testing.assert_array_equal(result.keep_mask, expected)
    assert not seen
    assert result.qubo_energy == pytest.approx(pruning_energy(expected, scores, pairs, config, 2))


def test_nearly_symmetric_redundancy_repairs_the_minimum_energy_flip():
    scores = np.array([1., .5, .5])
    pairs = np.array([[0., .5, .500003], [.500004, 0., 0.], [.500003, 0., 0.]])
    config = QPruneConfig(redundancy_weight=1.)
    pruner = IsingStructuredPruner(Mock(solve=lambda _: [1, -1, -1, 1]), config)
    symmetric = (pairs + pairs.T) / 2
    candidates = ([1, 1, 0], [1, 0, 1])
    candidate_energies = [pruning_energy(bits, scores, symmetric, config, 2) for bits in candidates]
    result = pruner.select_units(scores, pairs, 2)
    np.testing.assert_array_equal(result.keep_mask, candidates[np.argmin(candidate_energies)])
    assert result.qubo_energy == min(candidate_energies)
    assert result.raw_cardinality_violation == 1
    qubo = pruner.build_qubo_matrix(scores, pairs, 2)
    np.testing.assert_array_equal(qubo, qubo.T)


@pytest.mark.parametrize("parameter", ["weight", "bias"])
def test_parametrized_producer_rejected_without_changing_parameters(parameter):
    layer = nn.Linear(2, 4)
    parametrize.register_parametrization(layer, parameter, nn.Softplus())
    originals = {name: value.detach().clone() for name, value in layer.named_parameters()}
    mask = torch.tensor([True, False, True, False])
    pruner = IsingStructuredPruner(config=QPruneConfig(use_ising=False))
    with pytest.raises(ValueError, match="parametrized"):
        pruner.apply_mask_in_place(layer, mask)
    with pytest.raises(ValueError, match="parametrized"):
        pruner.prune_layer(layer, layer)
    with pytest.raises(ValueError, match="parametrized"):
        pruner.prune_sequential_pair(layer, None, mask)
    for name, value in layer.named_parameters():
        assert torch.equal(value, originals[name])


@pytest.mark.parametrize("role", ["consumer", "norm"])
def test_parametrized_following_layer_rejected_when_slicing(role):
    layer, consumer, norm = nn.Linear(2, 4), nn.Linear(4, 2), nn.BatchNorm1d(4)
    parametrize.register_parametrization(consumer if role == "consumer" else norm,
                                         "weight", nn.Softplus())
    mask = torch.tensor([True, False, True, False])
    with pytest.raises(ValueError, match="parametrized"):
        IsingStructuredPruner.prune_sequential_pair(layer, consumer, mask, norm)


def test_legacy_weight_norm_rejected_without_partial_mutation():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        layer = nn.utils.weight_norm(nn.Linear(2, 4))
    originals = {name: value.detach().clone() for name, value in layer.named_parameters()}
    mask = torch.tensor([True, False, True, False])
    with pytest.raises(ValueError, match="parametrized"):
        IsingStructuredPruner.apply_mask_in_place(layer, mask)
    with pytest.raises(ValueError, match="parametrized"):
        IsingStructuredPruner.prune_sequential_pair(layer, None, mask)
    for name, value in layer.named_parameters():
        assert torch.equal(value, originals[name])


@pytest.mark.parametrize("penalty", [np.uint8(4), np.int8(100)])
def test_numpy_integer_penalties_match_python_float(penalty):
    scores = np.array([1., .7, .4, .2])
    pairs = np.array([[0., .3, .1, 0.], [.3, 0., .2, .1], [.1, .2, 0., .4], [0., .1, .4, 0.]])
    cfg_np = QPruneConfig(
        keep_ratio=np.float32(0.5),
        redundancy_weight=np.uint8(1),
        cardinality_penalty=penalty,
        use_ising=False,
    )
    cfg_py = QPruneConfig(
        keep_ratio=0.5,
        redundancy_weight=1.0,
        cardinality_penalty=float(penalty),
        use_ising=False,
    )
    assert isinstance(cfg_np.cardinality_penalty, float)
    assert isinstance(cfg_np.redundancy_weight, float)
    assert isinstance(cfg_np.keep_ratio, float)
    q_np = IsingStructuredPruner(config=cfg_np).build_qubo_matrix(scores, pairs, 2)
    q_py = IsingStructuredPruner(config=cfg_py).build_qubo_matrix(scores, pairs, 2)
    np.testing.assert_allclose(q_np, q_py, rtol=0, atol=1e-12)


@pytest.mark.parametrize("convolution,groups", [(False, 1), (True, 1), (True, 2)])
def test_physical_pair_exact_masked_output_and_parameter_counts(convolution, groups):
    if convolution:
        layer = nn.Conv2d(4, 6, 3, padding=2, dilation=2, groups=groups, padding_mode="reflect")
        consumer = nn.Conv2d(6, 4, 3, padding=1, groups=groups)
        norm = nn.BatchNorm2d(6, eps=.25)
        inputs = torch.arange(4 * 5 * 5).reshape(1, 4, 5, 5).double() % 7
    else:
        layer, norm, consumer = nn.Linear(4, 6), nn.BatchNorm1d(6, eps=.25), nn.Linear(6, 4)
        inputs = torch.arange(20).reshape(5, 4).double() % 7
    model = nn.Sequential(layer, norm, consumer).double().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            values = torch.arange(parameter.numel()).reshape_as(parameter) % 5 - 2.
            parameter.copy_(values / 4.)
        norm.running_mean.copy_(torch.arange(6.))
        norm.running_var.fill_(.75)
        norm.num_batches_tracked.fill_(9)
    layer.weight.requires_grad_(False)
    norm.bias.requires_grad_(False)
    mask = torch.tensor([True, False, True, False, True, True])
    small = nn.Sequential(*IsingStructuredPruner.prune_sequential_pair(layer, consumer, mask, norm))
    num_params = lambda module: sum(p.numel() for p in module.parameters())
    assert all(num_params(a) < num_params(b) for a, b in zip(small, model))
    assert small[1].num_batches_tracked == 9 and small[1].num_features == 4
    assert all(not m.training for m in small)
    assert not small[0].weight.requires_grad and not small[1].bias.requires_grad
    assert small[2].weight.requires_grad and small[2].weight.dtype == torch.float64
    assert torch.equal(small[0](inputs), layer(inputs)[:, mask])
    IsingStructuredPruner.apply_mask_in_place(layer, mask)
    original = norm(layer(inputs))
    assert torch.equal(small[1](small[0](inputs)), original[:, mask])
    original[:, ~mask] = 0
    assert torch.equal(small(inputs), consumer(original))
    assert consumer.bias.data_ptr() != small[2].bias.data_ptr()


def test_optional_modules_and_stateless_batchnorm():
    layer = nn.Linear(3, 4, bias=False)
    mask = torch.tensor([True, False, True, False])
    producer, = IsingStructuredPruner.prune_sequential_pair(layer, None, mask)
    assert producer.bias is None and producer.weight.shape == (2, 3)
    norm = nn.BatchNorm1d(4, affine=False, track_running_stats=False)
    producer, norm = IsingStructuredPruner.prune_sequential_pair(layer, None, mask, norm)
    assert norm.num_features == 2 and norm.weight is norm.running_mean is None
    assert producer.training and norm.training


def test_invalid_runtime_inputs():
    layer = nn.Linear(2, 3)
    pruner = IsingStructuredPruner(LocalSearchSampler())
    with pytest.raises(ValueError, match="calibration"):
        pruner.prune_layer(layer, layer)
    with pytest.raises(ValueError, match="loss_fn"):
        IsingStructuredPruner(config=QPruneConfig(
            use_ising=False, saliency_metric="taylor_first_order")).prune_layer(layer, layer)
    for width in (0, 3, 1.4):
        with pytest.raises(ValueError, match="num_keep"):
            pruner.select_units(np.ones(3), np.zeros((3, 3)), width)
    with pytest.raises(ValueError, match="spin rows"):
        IsingStructuredPruner(Mock(solve=lambda _: [1, 0, 1, 1])).select_units(
            np.ones(3), np.zeros((3, 3)), 2)
    with pytest.raises(ValueError, match="boolean vector"):
        pruner.apply_mask_in_place(layer, torch.ones(3))
    with pytest.raises(ValueError, match="input width"):
        pruner.prune_sequential_pair(layer, nn.Linear(4, 2), torch.tensor([True, False, True]))
    with pytest.raises(ValueError, match="equal retained counts"):
        pruner.prune_sequential_pair(nn.Conv2d(4, 4, 1, groups=2), None,
                                     torch.tensor([True, True, False, True]))


def test_qprune_grouped_and_legacy_module_aliases():
    import importlib

    canonical = importlib.import_module("kaiwu.torch_plugin.optimization.qprune")
    legacy = importlib.import_module("kaiwu.torch_plugin.qprune")
    opt_pkg = importlib.import_module("kaiwu.torch_plugin.optimization")
    assert legacy is canonical
    assert opt_pkg.IsingStructuredPruner is IsingStructuredPruner
    assert canonical.QPruneConfig is QPruneConfig
    assert canonical.QPruneResult is QPruneResult

