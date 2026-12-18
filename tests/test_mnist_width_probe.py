"""Inspecting the MNIST width must not perturb the shuffled epoch."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


@pytest.mark.parametrize("explicit_generator", [False, True])
def test_width_inspection_preserves_epoch_order(explicit_generator):
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/loadMNIST.py"
    spec = importlib.util.spec_from_file_location("mnist_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def run(probe):
        generator = torch.Generator().manual_seed(42) if explicit_generator else None
        dataset = TensorDataset(torch.ones(16, 7), torch.arange(16))
        data = module.MNISTDataLoader()
        data.train_loader = DataLoader(dataset, batch_size=3, shuffle=True, generator=generator)
        if probe:
            assert data.get_input_size() == 7
        return torch.cat([labels for _, labels in data.train_loader]), torch.rand(4)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        reference = run(False)
        torch.random.default_generator.manual_seed(123)
        torch.testing.assert_close(run(True), reference)

    data = module.MNISTDataLoader()
    data.train_loader = DataLoader([([torch.ones(2), torch.ones(5)], 0)])
    assert data.get_input_size() == [2, 5]
