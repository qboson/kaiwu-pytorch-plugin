"""License-free QMoE objective, routing, sparse execution and gradient tests."""

import importlib
from contextlib import contextmanager
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn

import kaiwu.torch_plugin as plugin
from kaiwu.torch_plugin import IsingMoERouter, QMoEConfig, QMoELayer
from kaiwu.torch_plugin._kaiwu_compat import qubo_matrix_to_ising_matrix
from test_qdeq import LocalSearchSampler


@pytest.fixture(autouse=True)
def live_plugin_names():
    """Rebind the imported plugin names before each test.

    Other test modules delete ``kaiwu.torch_plugin*`` from ``sys.modules`` while
    they are collected, so names bound when this module is imported can belong
    to a stale generation once a test runs in the full suite.
    """
    global plugin, QMoEConfig, IsingMoERouter, QMoELayer
    plugin = importlib.import_module("kaiwu.torch_plugin")
    QMoEConfig, IsingMoERouter, QMoELayer = plugin.QMoEConfig, plugin.IsingMoERouter, plugin.QMoELayer


def routing_energy(scores, mask, coupling, cfg):
    """Evaluates the stated routing objective directly, including its constants."""
    tokens, experts = scores.shape
    target = tokens * cfg.top_k / experts
    pairs = sum(coupling[i, j] * (mask[:, i] * mask[:, j]).sum()
                for i in range(experts) for j in range(i + 1, experts))
    return (-(scores * mask).sum()
            + cfg.capacity_penalty * ((mask.sum(1) - cfg.top_k) ** 2).sum()
            + cfg.balance_penalty * ((mask.sum(0) - target) ** 2).sum()
            + cfg.coupling_strength * pairs)


class ExhaustiveSampler:
    """Returns the worst row first, then a true Ising maximizer with negative auxiliary spin."""

    def solve(self, ising_mat):
        bits = np.array(list(np.ndindex(*(2,) * (len(ising_mat) - 1))))
        spins = -np.column_stack((2 * bits - 1, np.ones(len(bits))))
        objective = ((spins @ ising_mat) * spins).sum(axis=1)
        return spins[[objective.argmin(), objective.argmax()]]


def test_public_api_and_default_config():
    assert {"IsingMoERouter", "QMoEConfig", "QMoELayer"} <= set(plugin.__all__)
    cfg = QMoEConfig()
    assert (cfg.num_experts, cfg.top_k, cfg.max_tokens_per_qubo) == (4, 2, 8)
    assert (cfg.capacity_penalty, cfg.balance_penalty, cfg.coupling_strength) == (4, 1, 0.5)
    assert cfg.temperature == 1 and cfg.learnable_coupling and cfg.enforce_exact_topk and cfg.use_ising
    with pytest.raises(ValueError, match="sampler"):
        IsingMoERouter(3)(torch.ones(1, 3))
    with pytest.raises(ValueError, match="experts"):
        QMoELayer(3, experts=[nn.Identity()])


@pytest.mark.parametrize("field,value", [
    ("num_experts", 1), ("num_experts", 4.0), ("top_k", 0), ("top_k", 5), ("top_k", True),
    ("capacity_penalty", -1), ("capacity_penalty", float("nan")), ("balance_penalty", -1),
    ("coupling_strength", float("inf")), ("coupling_strength", -0.1), ("learnable_coupling", 1),
    ("max_tokens_per_qubo", 0), ("temperature", 0), ("temperature", -1), ("temperature", "1"),
    ("enforce_exact_topk", None), ("use_ising", "false"),
])
def test_invalid_config(field, value):
    with pytest.raises(ValueError, match=field):
        QMoEConfig(**{field: value})


def test_full_objective_matches_qubo_and_both_spin_gauges():
    cfg = QMoEConfig(num_experts=3, top_k=2, capacity_penalty=2.3, balance_penalty=0.7,
                     coupling_strength=1.2, learnable_coupling=False)
    router = IsingMoERouter(2, config=cfg).double()
    raw = torch.tensor([[9., -2., 3.], [4., 8., -5.], [-7., 1., 7.]], dtype=torch.float64)
    router.coupling_raw.copy_(raw)
    assert "coupling_raw" in dict(router.named_buffers())
    coupling = np.array([[0., 1., -2.], [1., 0., -2.], [-2., -2., 0.]])
    np.testing.assert_array_equal(router.get_coupling_matrix().numpy(), coupling)
    scores = np.array([[0.2, 0.7, 0.1], [0.99, 0.0, 0.01]])
    qubo = router.build_qubo_matrix(torch.from_numpy(scores))
    ising, offset = qubo_matrix_to_ising_matrix(qubo)
    constant = routing_energy(scores, np.zeros_like(scores), coupling, cfg)
    for bits in np.ndindex(*(2,) * scores.size):
        binary = np.array(bits)
        expected = routing_energy(scores, binary.reshape(scores.shape), coupling, cfg)
        energy = router.evaluate_qubo_energy(qubo, binary)
        assert energy + constant == pytest.approx(expected)
        for aux in (1, -1):
            spins = aux * np.r_[2 * binary - 1, 1]
            assert offset - spins @ ising @ spins == pytest.approx(energy)


def test_joint_routing_balances_identical_tokens_and_beats_greedy():
    x = torch.ones(2, 1)
    cfg = QMoEConfig(num_experts=2, top_k=1)
    joint = IsingMoERouter(1, ExhaustiveSampler(), cfg)
    greedy = IsingMoERouter(1, config=QMoEConfig(num_experts=2, top_k=1, use_ising=False))
    with torch.no_grad():
        joint.gate.weight.zero_()
        joint.gate.bias.copy_(torch.tensor([1., 0.]))
    greedy.load_state_dict(joint.state_dict())
    _, joint_mask = joint(x)
    _, greedy_mask = greedy(x)
    assert joint_mask.sum(0).tolist() == [1, 1]
    assert greedy_mask.sum(0).tolist() == [2, 0]
    assert joint.get_last_stats()["qubo_energy"] < greedy.get_last_stats()["qubo_energy"]
    assert joint.get_last_stats()["raw_cardinality_violations"] == 0
    assert greedy.get_last_stats()["qubo_chunks"] == greedy.get_last_stats()["solver_time_s"] == 0


@pytest.mark.parametrize("interaction,expected", [(-1., [1, 0, 1]), (1., [1, 1, 0])])
def test_coupling_changes_solved_expert_pair(interaction, expected):
    cfg = QMoEConfig(num_experts=3, top_k=2, balance_penalty=0, coupling_strength=1)
    router = IsingMoERouter(1, ExhaustiveSampler(), cfg)
    with torch.no_grad():
        router.gate.bias.copy_(torch.tensor([1., 0.5, 0.]))
        router.coupling_raw[0, 2] = router.coupling_raw[2, 0] = interaction
    _, mask = router(torch.zeros(1, 1))
    assert mask[0].tolist() == expected


@pytest.mark.parametrize("repair", [False, True])
def test_single_sample_cardinality_repair_uses_energy_and_preserves_valid_rows(repair):
    raw = np.array([[1, 1, 0], [0, 0, 0], [1, 1, 1]])
    sampler = Mock()
    sampler.solve.return_value = -np.r_[2 * raw.ravel() - 1, 1]
    cfg = QMoEConfig(num_experts=3, enforce_exact_topk=repair, coupling_strength=1,
                     balance_penalty=0)
    router = IsingMoERouter(2, sampler, cfg)
    with torch.no_grad():
        router.gate.bias.copy_(torch.tensor([1., 0., -2.]))
        router.coupling_raw.copy_(torch.tensor([[0., 1., -2.], [1., 0., 3.], [-2., 3., 0.]]))
    x = torch.zeros(3, 2)
    weights, mask = router(x)
    expected = np.array([[1, 1, 0], [1, 0, 1], [1, 0, 1]]) if repair else raw
    np.testing.assert_array_equal(mask.numpy(), expected)
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights.sum(1), torch.tensor(expected.any(1), dtype=x.dtype))
    stats = router.get_last_stats()
    assert stats["raw_cardinality_violations"] == 2
    qubo = router.build_qubo_matrix(router.gate(x).softmax(-1))
    assert stats["qubo_energy"] == pytest.approx(router.evaluate_qubo_energy(qubo, expected))


@pytest.mark.parametrize("invalid", [np.zeros(4), np.ones((0, 5)), np.ones((1, 2, 5)), np.zeros(5)])
def test_invalid_sampler_output(invalid):
    sampler = Mock()
    sampler.solve.return_value = invalid
    with pytest.raises(RuntimeError, match="spin"):
        IsingMoERouter(2, sampler)(torch.zeros(1, 2))


def test_chunk_limits_context_and_aggregate_stats(monkeypatch):
    cfg = QMoEConfig(num_experts=3, top_k=2, max_tokens_per_qubo=3)
    sampler = LocalSearchSampler()
    sources = []
    widths = []
    solve = sampler.solve

    @contextmanager
    def context(source):
        sources.append(source)
        try:
            yield
        finally:
            sources.pop()

    def record(ising):
        assert sources == ["qmoe"]
        widths.append(ising.shape)
        return solve(ising)

    monkeypatch.setattr(plugin.qmoe, "kpp_caller_context", context)
    monkeypatch.setattr(sampler, "solve", record)
    router = IsingMoERouter(2, sampler, cfg).double()
    x = torch.arange(16, dtype=torch.float64).reshape(2, 4, 2).transpose(0, 1)
    weights, mask = router(x)
    assert widths == [(10, 10), (10, 10), (7, 7)]
    assert mask.shape == weights.shape == (4, 2, 3)
    assert torch.all(mask.sum(-1) == cfg.top_k)
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(x[..., 0]))
    assert torch.all(weights[mask == 0] == 0)
    stats = router.get_last_stats()
    assert stats["qubo_chunks"] == 3 and stats["solver_time_s"] > 0
    loads = mask.reshape(-1, 3).sum(0).numpy()
    shares = loads[loads > 0] / loads.sum()
    assert stats["expert_loads"] == loads.tolist()
    assert stats["active_experts"] == len(shares)
    assert stats["load_cv"] == pytest.approx(loads.std() / loads.mean())
    assert stats["load_entropy"] == pytest.approx(-sum(shares * np.log(shares)))
    probs = router.gate(x).softmax(-1).reshape(-1, 3).detach()
    energy = sum(router.evaluate_qubo_energy(router.build_qubo_matrix(p), m.numpy())
                 for p, m in zip(probs.split(3), mask.reshape(-1, 3).split(3)))
    assert stats["qubo_energy"] == pytest.approx(energy)
    stats["expert_loads"].clear()
    assert router.get_last_stats()["expert_loads"] == loads.tolist()


@pytest.mark.parametrize("dtype,shape,top_k", [
    (torch.float32, (5, 3), 1), (torch.float64, (2, 3, 3), 2),
])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_default_mlp_sparse_forward_and_ste_gradients(dtype, shape, top_k, device):
    torch.manual_seed(21)
    cfg = QMoEConfig(num_experts=3, top_k=top_k, temperature=0.7)
    layer = QMoELayer(3, LocalSearchSampler(), cfg, hidden_dim=5).to(device=device, dtype=dtype)
    x = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    result = layer(x)
    with torch.no_grad():
        weights, mask = layer.router(x)
        selected = (layer.router.gate(x) / cfg.temperature).masked_fill(mask == 0, -torch.inf)
        torch.testing.assert_close(weights, selected.softmax(-1))
        dense = sum(weights[..., i, None] * expert(x) for i, expert in enumerate(layer.experts))
    torch.testing.assert_close(result, dense)
    assert result.shape == x.shape and result.dtype == dtype and result.device == x.device
    result.square().sum().backward()
    for param in (x, layer.router.gate.weight, layer.router.gate.bias, layer.router.coupling_raw):
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()
    grad = layer.router.coupling_raw.grad
    torch.testing.assert_close(grad, grad.T)
    assert torch.all(grad.diagonal() == 0)
    for expert, load in zip(layer.experts, layer.get_last_stats()["expert_loads"]):
        assert (expert[0].weight.grad is not None) == (load > 0)


def test_custom_experts_only_receive_assigned_tokens():
    cfg = QMoEConfig(num_experts=3, top_k=1, use_ising=False)
    experts = [nn.Linear(2, 2, bias=False) for _ in range(3)]
    layer = QMoELayer(2, config=cfg, experts=experts)
    calls = [[] for _ in experts]
    with torch.no_grad():
        layer.router.gate.weight.copy_(torch.tensor([[1., 0.], [-1., 0.], [0., 0.]]))
        layer.router.gate.bias.zero_()
        for i, expert in enumerate(experts):
            expert.weight.copy_((i + 1) * torch.eye(2))
            expert.register_forward_pre_hook(lambda _, args, log=calls[i]: log.append(args[0]))
    x = torch.tensor([[1., 3.], [-1., -7.], [2., 9.]])
    torch.testing.assert_close(layer(x), x * torch.tensor([[1.], [2.], [1.]]))
    assert list(map(len, calls)) == [1, 1, 0]
    torch.testing.assert_close(calls[0][0], x[[0, 2]])
    torch.testing.assert_close(calls[1][0], x[[1]])


def test_greedy_ranks_logits_even_when_gate_probabilities_underflow():
    router = IsingMoERouter(1, config=QMoEConfig(use_ising=False))
    with torch.no_grad():
        router.gate.bias.copy_(torch.tensor([0., -130., -120., -110.]))
    _, mask = router(torch.zeros(1, 1))
    assert mask.tolist() == [[1., 0., 0., 1.]]


def test_unrepaired_empty_dispatch_allows_zero_gradient_backward():
    sampler = Mock()
    sampler.solve.return_value = np.array([-1, -1, -1, -1, 1])
    layer = QMoELayer(2, sampler, QMoEConfig(enforce_exact_topk=False))
    x = torch.ones(1, 2, requires_grad=True)
    output = layer(x)
    torch.testing.assert_close(output, torch.zeros_like(x))
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    torch.testing.assert_close(layer.router.gate.bias.grad, torch.zeros(4))
    assert all(param.grad is None for expert in layer.experts for param in expert.parameters())


def test_auxiliary_losses_train_gate_and_effective_interactions():
    layer = QMoELayer(2, config=QMoEConfig(num_experts=2))
    with torch.no_grad():
        layer.router.coupling_raw.copy_(torch.tensor([[5., 3.], [1., 7.]]))
        layer.router.gate.bias.copy_(torch.tensor([1., -1.]))
    regularizer = layer.coupling_regularization_loss()
    balance = layer.soft_load_balance_loss(torch.zeros(2, 2))
    assert regularizer.item() == 2
    assert balance.item() > 0
    (regularizer + balance).backward()
    assert layer.router.coupling_raw.grad.abs().sum() and layer.router.gate.bias.grad.abs().sum()


def test_qmoe_grouped_and_legacy_module_aliases():
    import importlib

    canonical = importlib.import_module("kaiwu.torch_plugin.quantum_ai.qmoe")
    legacy = importlib.import_module("kaiwu.torch_plugin.qmoe")
    assert legacy is canonical
    assert canonical.QMoELayer is QMoELayer
    assert canonical.IsingMoERouter is IsingMoERouter
    assert canonical.QMoEConfig is QMoEConfig

