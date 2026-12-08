"""Offline integration checks for the GCN/KPP node-classification example."""

from dataclasses import replace
import importlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(name="example", autouse=True)
def load_example(monkeypatch):
    """Import the actual example without replacing any Kaiwu SDK modules."""
    monkeypatch.syspath_prepend(str(ROOT))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    module = importlib.import_module("example.node_classification.train")
    yield module
    torch.set_num_threads(previous_threads)


def test_simple_graph_normalization_and_permutation_equivariance(example):
    """Reverse/duplicate citations must not act like additional graph weights."""
    data = importlib.import_module(example.__package__ + ".data")
    models = importlib.import_module(example.__package__ + ".models")
    adjacency = data.normalized_adjacency(3, [[0, 1], [1, 0], [0, 1], [0, 0]])
    expected = torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    assert adjacency.layout == torch.sparse_coo
    torch.testing.assert_close(adjacency.to_dense(), expected)

    layer = models.GraphConvolution(2, 4)
    features = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]])
    permutation = torch.tensor([2, 0, 1])
    permuted = expected[permutation][:, permutation].to_sparse()
    torch.testing.assert_close(
        layer(features[permutation], permuted), layer(features, adjacency)[permutation],
    )


def test_fixed_stratified_split_is_disjoint_and_reproducible(example):
    """Model randomness must not change the selected supervised node IDs."""
    data = importlib.import_module(example.__package__ + ".data")
    labels = torch.arange(3).repeat_interleave(30)
    masks = data.stratified_masks(labels, 5, 15, 30, 42)
    torch.manual_seed(123)
    repeated = data.stratified_masks(labels, 5, 15, 30, 42)
    for mask, other in zip(masks, repeated):
        torch.testing.assert_close(mask, other)
    train, validation, test = masks
    assert not ((train & validation) | (train & test) | (validation & test)).any()
    torch.testing.assert_close(torch.bincount(labels[train]), torch.tensor([5, 5, 5]))
    assert (train.sum(), validation.sum(), test.sum()) == (15, 15, 30)
    with pytest.raises(ValueError, match="Not enough nodes"):
        data.stratified_masks(labels, 5, 50, 30, 42)


def test_plain_text_cora_preserves_node_ids_and_zero_feature_rows(example):
    """The text reader must map citation IDs rather than assume row-number IDs."""
    data = importlib.import_module(example.__package__ + ".data")
    rows = [f"paper_{index}\t{index % 2}\t1\t{'B' if index % 2 else 'A'}"
            for index in range(1560)]
    rows[2] = "paper_2\t0\t0\tA"
    graph = data.parse_cora("\n".join(rows), "paper_1 paper_0\npaper_0 paper_1")
    assert graph.class_names == ("A", "B")
    torch.testing.assert_close(graph.features[:3],
                               torch.tensor([[0.0, 1.0], [0.5, 0.5], [0.0, 0.0]]))
    torch.testing.assert_close(graph.adjacency.to_dense()[:2, :2], torch.full((2, 2), 0.5))
    assert graph.adjacency.values().numel() == 1562
    with pytest.raises(ValueError, match="known node IDs"):
        data.parse_cora("\n".join(rows), "paper_0 missing")


def test_kpp_hidden_conditional_matches_exhaustive_energy_marginal():
    """Check the conditional mean used for classification against native energies."""
    rbm = RestrictedBoltzmannMachine(
        2, 2, quadratic_coef=torch.tensor([[0.8, -0.3], [-0.2, 0.6]]),
        linear_bias=torch.tensor([0.1, -0.1, 0.3, -0.2]), device="cpu",
    )
    hidden = torch.tensor(list(itertools.product([0.0, 1.0], repeat=2)))
    visible = torch.tensor([[1.0, 0.0]]).expand(hidden.shape[0], -1)
    probabilities = torch.softmax(-rbm(torch.cat((visible, hidden), dim=1)), dim=0)
    exact_mean = probabilities @ hidden
    torch.testing.assert_close(rbm.get_hidden(visible[:1])[0, 2:], exact_mean)


def test_supervised_gradients_reach_both_gcn_layers_and_kpp_rbm(example):
    """The graph encoder is trainable through KPP's hidden conditional mean."""
    data = importlib.import_module(example.__package__ + ".data")
    models = importlib.import_module(example.__package__ + ".models")
    torch.manual_seed(3)
    graph = data.make_sbm(nodes_per_class=20)
    model = models.NodeClassifier(12, 3, hidden=8, embedding=4, rbm_hidden=5,
                                  dropout=0, use_rbm=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    # The residual readout starts at zero; after its first update the supervised
    # signal must also reach the representation branch and KPP couplings.
    for _ in range(2):
        optimizer.zero_grad()
        logits, _ = model(graph.features, graph.adjacency)
        torch.nn.functional.cross_entropy(
            logits[graph.train_mask], graph.labels[graph.train_mask],
        ).backward()
        optimizer.step()
    for parameter in (model.first.linear.weight, model.second.linear.weight,
                      model.visible_projection.weight, model.rbm.quadratic_coef,
                      model.classifier.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_gibbs_energy_term_updates_rbm_without_encoder_or_global_rng_gradients(example):
    """Detached observations and owned sampling isolate the auxiliary RBM update."""
    models = importlib.import_module(example.__package__ + ".models")
    rbm = RestrictedBoltzmannMachine(2, 3, device="cpu")
    observations = torch.tensor([[0.9, 0.1]]).repeat(32, 1).requires_grad_()
    generator = torch.Generator().manual_seed(10)
    before_rng = torch.get_rng_state().clone()
    before_bias = rbm.linear_bias.detach().clone()
    optimizer = torch.optim.SGD(rbm.parameters(), lr=0.1)
    loss, count = models.sampled_energy_loss(rbm, observations, generator, steps=2)
    torch.testing.assert_close(torch.get_rng_state(), before_rng)
    loss.backward()
    assert observations.grad is None
    assert count == 32
    optimizer.step()
    assert not torch.equal(rbm.linear_bias, before_bias)


def test_supplied_sampler_passes_through_native_kpp_ising_decode(example):
    """A controlled solver tests the SDK interface; it is not a hardware result."""
    models = importlib.import_module(example.__package__ + ".models")
    rbm = RestrictedBoltzmannMachine(2, 3, device="cpu")

    matrices = []

    def solve(matrix):
        """Return known Ising states including the auxiliary gauge spin."""
        matrices.append(matrix)
        return np.array([[1, -1, 1, -1, 1, 1], [-1, 1, -1, 1, -1, -1]])

    sampler = SimpleNamespace(solve=solve)
    loss, count = models.sampled_energy_loss(
        rbm, torch.full((4, 2), 0.5), torch.Generator().manual_seed(5), sampler=sampler,
    )
    assert matrices[0].shape == (6, 6)
    assert count == 2
    assert torch.isfinite(loss)
    loss.backward()
    assert rbm.quadratic_coef.grad is not None


@pytest.mark.parametrize("method", ["gcn", "gcn-rbm"])
def test_test_labels_cannot_change_training_or_checkpoint_selection(example, method):
    """Perturb held-out labels while preserving every training/validation input."""
    graph = example.make_sbm(nodes_per_class=20)
    labels = graph.labels.clone()
    labels[graph.test_mask] = (labels[graph.test_mask] + 1) % graph.num_classes
    changed = replace(graph, labels=labels)
    config = example.TrainConfig(epochs=5, patience=3, hidden=8, embedding=4, rbm_hidden=4)
    original = example.train_one(graph, method, 2, config)
    perturbed = example.train_one(changed, method, 2, config)
    assert original["history"] == perturbed["history"]
    assert original["selected_epoch"] == perturbed["selected_epoch"]
    assert original["train_accuracy"] == perturbed["train_accuracy"]
    assert original["val_accuracy"] == perturbed["val_accuracy"]


def test_zero_cd_is_an_identical_capacity_and_initialization_ablation(example):
    """Turning off the sampled loss produces the same supervised trajectory."""
    graph = example.make_sbm(nodes_per_class=20)
    config = example.TrainConfig(epochs=5, patience=3, cd_weight=0, hidden=8)
    reference = example.train_one(graph, "gcn-rbm-no-cd", 7, config)
    zero_cd = example.train_one(graph, "gcn-rbm", 7, config)
    assert reference["history"] == zero_cd["history"]
    assert reference["parameters"] == zero_cd["parameters"]
    assert reference["test_accuracy"] == zero_cd["test_accuracy"]
    assert reference["negative_samples"] == zero_cd["negative_samples"] == 0


def test_offline_cli_runs_all_methods_and_writes_reproducible_report(tmp_path):
    """Exercise real forward/backward/optimizer/sampling paths through the CLI."""
    output = tmp_path / "benchmark.json"
    command = [
        sys.executable, "-m", "example.node_classification.train", "--dataset", "sbm",
        "--epochs", "4", "--patience", "2", "--seeds", "0", "1", "--hidden", "8",
        "--output", str(output),
    ]
    result = subprocess.run(
        command, cwd=ROOT, env={**os.environ, "KPP_STATS_ENABLED": "false"},
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text())
    assert report["dataset"]["dataset"] == "sbm"
    assert report["split_sizes"] == {"train": 15, "validation": 15, "test": 30}
    assert report["device"] == "cpu"
    assert len(report["runs"]) == 6
    assert set(report["summary"]) == {"gcn", "gcn-rbm", "gcn-rbm-no-cd"}
    for run in report["runs"]:
        assert 0 <= run["test_accuracy"] <= 1
        assert 1 <= run["selected_epoch"] <= run["epochs_run"] <= 4
        expected_samples = 15 * run["epochs_run"] if run["method"] == "gcn-rbm" else 0
        assert run["negative_samples"] == expected_samples


def test_sa_cli_without_credentials_exits_before_interactive_license_prompt(monkeypatch):
    """A headless run must give actionable instructions rather than wait on stdin."""
    monkeypatch.delenv("KAIWU_USER_ID", raising=False)
    monkeypatch.delenv("KAIWU_SDK_CODE", raising=False)
    result = subprocess.run(
        [sys.executable, "-m", "example.node_classification.train", "--sampler", "sa"],
        cwd=ROOT, env={**os.environ, "KPP_STATS_ENABLED": "false"},
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 2
    assert "SA requires KAIWU_USER_ID and KAIWU_SDK_CODE" in result.stderr
    assert "Please enter user ID" not in result.stdout + result.stderr
