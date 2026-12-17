"""Exercise the plugin's compatibility with the installed Kaiwu SDK."""

import importlib

import numpy as np
import pytest
import torch

import kaiwu as kw
from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine
from kaiwu.torch_plugin._kaiwu_compat import PrecisionReducer


@pytest.mark.parametrize("model_type", [BoltzmannMachine, RestrictedBoltzmannMachine])
@pytest.mark.parametrize("reduce_precision", [False, True])
def test_sdk_sampling_and_training(model_type, reduce_precision):
    """Run SDK solving, sample conversion, and a model update end to end."""
    if model_type is RestrictedBoltzmannMachine:
        model = model_type(2, 2, device="cpu")
    else:
        model = model_type(4, device="cpu")
    with torch.no_grad():
        model.quadratic_coef.fill_(0.25)
        model.linear_bias.copy_(torch.tensor([0.25, -0.5, 0.75, -1.0]))
    sampler = kw.classical.BruteForceOptimizer()
    if reduce_precision:
        sampler = PrecisionReducer(
            sampler, precision=8, truncated_precision=8, target_bits=100
        )

    samples = model.sample(sampler)
    assert samples.ndim == 2 and samples.shape[1] == 4
    assert torch.all((samples == 0) | (samples == 1))
    states = torch.tensor(list(np.ndindex(2, 2, 2, 2)), dtype=torch.float32)
    torch.testing.assert_close(model(samples), model(states).min().expand(len(samples)))

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    previous_bias = model.linear_bias.detach().clone()
    loss = model.objective(1 - samples, samples)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(previous_bias, model.linear_bias)


def test_sdk_conditional_sampling():
    """Conditional BM sampling preserves each supplied visible state."""
    model = BoltzmannMachine(4, device="cpu")
    visible = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    sampler = kw.classical.BruteForceOptimizer()
    for state in visible:
        samples = model.condition_sample(sampler, state.unsqueeze(0))
        torch.testing.assert_close(samples[:, :2], state.expand(len(samples), -1))


@pytest.mark.parametrize(
    "task_mode, modern_mode, legacy_mode",
    [
        ("optimization", "optimization", "quota"),
        ("OPTIMIZATION", "optimization", "quota"),
        ("quota", "optimization", "quota"),
        ("QUOTA", "optimization", "quota"),
        ("sampling", "sampling", "sample"),
        ("SAMPLING", "sampling", "sample"),
        ("sample", "sampling", "sample"),
        ("SAMPLE", "sampling", "sample"),
        (None, None, None),
    ],
)
def test_task_mode_aliases(task_mode, modern_mode, legacy_mode):
    """Old and new configurations select the installed SDK's equivalent mode."""
    compat = importlib.import_module("kaiwu.torch_plugin._kaiwu_compat")
    expected = modern_mode if hasattr(kw.cim, "TaskMode") else legacy_mode
    assert compat.normalize_task_mode(task_mode) == expected


def test_unknown_task_mode_is_rejected():
    """A misspelled mode must not silently submit a different kind of task."""
    compat = importlib.import_module("kaiwu.torch_plugin._kaiwu_compat")
    with pytest.raises(ValueError, match="task mode"):
        compat.normalize_task_mode("samplng")


@pytest.mark.parametrize(
    "module_name, class_name",
    [
        ("full_boltzmann_machine", "BoltzmannMachine"),
        ("equilibrium_propagation", "EquilibriumPropagation"),
        ("maifs.plugin", "FeatureSelectionWrapper"),
    ],
)
def test_legacy_checkpoint_allowlist(module_name, class_name, monkeypatch, tmp_path):
    """Old model files remain loadable with the same explicit allowlist."""
    legacy_name = f"kaiwu.torch_plugin.{module_name}"
    model_class = getattr(importlib.import_module(legacy_name), class_name)
    checkpoint = tmp_path / "legacy.pt"
    with monkeypatch.context() as patch:
        patch.setattr(model_class, "__module__", legacy_name)
        torch.save(model_class, checkpoint)
    with torch.serialization.safe_globals([model_class]):
        assert torch.load(checkpoint, weights_only=True) is model_class


@pytest.mark.parametrize("suffix", ["", ".plugin", ".qubo"])
def test_feature_selection_module_aliases(suffix):
    """Old feature-selection imports resolve to the same optimization modules."""
    package = "kaiwu.torch_plugin"
    current = importlib.import_module(f"{package}.optimization{suffix}")
    assert importlib.import_module(f"{package}.maifs{suffix}") is current
    assert importlib.import_module(f"{package}.optimization.maifs{suffix}") is current
