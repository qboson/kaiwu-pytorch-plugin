"""Exercise the actual torchvision pipeline without network or MNIST files."""
import importlib.util
import pickle
from pathlib import Path

import pytest
import torch


@pytest.fixture
def loader(monkeypatch):
    datasets = pytest.importorskip("torchvision").datasets
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/loadMNIST.py"
    spec = importlib.util.spec_from_file_location("qvae_mnist_loader", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def fake_mnist(*, root, train, download, transform):
        return datasets.FakeData(7 if train else 5, (1, 28, 28), transform=transform)

    monkeypatch.setattr(mod, "MNIST", fake_mnist)
    return mod


def test_default_pipeline_is_serializable(loader):
    train, test = loader.loadMNIST(use_cuda=True, num_evts_train=4)
    assert train.pin_memory and test.pin_memory
    assert train.num_workers == test.num_workers == 0
    copy = pickle.loads(pickle.dumps(train.dataset))
    torch.testing.assert_close(copy[0], train.dataset[0])
    assert copy[0][0].shape == (784,)


def test_spawn_worker_matches_synchronous_batches(loader):
    train, test = loader.MNISTDataLoader(batch_size=2, num_workers=1).load()
    assert train.num_workers == test.num_workers == 1
    assert not train.pin_memory and not test.pin_memory
    test.multiprocessing_context = "spawn"
    batches = list(test)
    assert [x.shape for x, _ in batches] == [(2, 784), (2, 784), (1, 784)]
    _, reference = loader.loadMNIST(batch_size=2)
    torch.testing.assert_close(batches, list(reference))
