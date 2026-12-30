"""Inspecting MNIST dimensions must not consume a shuffled training batch."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset


@pytest.fixture
def wrapper():
    """Import only the example loader, without downloading any images."""
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/loadMNIST.py"
    spec = importlib.util.spec_from_file_location("mnist_loader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MNISTDataLoader()


@pytest.mark.parametrize("explicit_generator", [False, True])
def test_input_size_preserves_shuffle_and_rng(wrapper, explicit_generator):
    """An optional shape query must leave the seeded first epoch unchanged."""
    data = TensorDataset(torch.zeros(12, 784), torch.arange(12))
    subset = Subset(data, list(range(1, 12)))
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator() if explicit_generator else torch.default_generator
        generator.manual_seed(42)
        wrapper.train_loader = DataLoader(
            subset, batch_size=4, shuffle=True, generator=generator if explicit_generator else None,
        )
        initial = generator.get_state()
        expected = torch.cat([labels for _, labels in wrapper.train_loader])
        generator.set_state(initial)
        assert wrapper.get_input_size() == 784
        assert torch.equal(generator.get_state(), initial)
        assert torch.equal(torch.cat([labels for _, labels in wrapper.train_loader]), expected)


def test_input_size_preserves_multiple_inputs(wrapper):
    """Keep default collation of multiple inputs and list-valued dimensions."""
    dataset = [((torch.zeros(10), torch.zeros(20)), 0)]
    wrapper.train_loader = DataLoader(dataset, batch_size=1)
    assert wrapper.get_input_size() == [10, 20]
