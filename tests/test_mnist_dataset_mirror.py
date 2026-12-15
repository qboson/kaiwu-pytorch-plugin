import runpy
import struct
from pathlib import Path

import pytest


EXAMPLE = Path(__file__).resolve().parents[1] / "example" / "qvae_mnist"


@pytest.fixture
def dataset_loader():
    pytest.importorskip("torchvision")
    return runpy.run_path(str(EXAMPLE / "utils" / "loadMNIST.py"))["loadMNIST"]


@pytest.mark.parametrize(
    ("name", "cache_name"),
    [("mnist", "MNIST"), ("fashion-mnist", "FashionMNIST"), ("kmnist", "KMNIST")],
)
def test_mirror_preserves_dataset_checksums_and_cache(name, cache_name, dataset_loader, tmp_path, monkeypatch):
    from torchvision.datasets import mnist

    original = getattr(mnist, cache_name)
    original_mirrors = tuple(original.mirrors)
    mirror = "https://data.example.test/datasets/" + name
    requests = []

    def download(url, download_root, filename, md5):
        requests.append((url, filename, md5))
        cache = tmp_path / cache_name / "raw"
        assert Path(download_root) == cache
        if "-images-" in filename:
            data = struct.pack(">IIII", 2051, 2, 28, 28) + bytes(2 * 28 * 28)
        else:
            data = struct.pack(">II", 2049, 2) + bytes([0, 1])
        (cache / filename.removesuffix(".gz")).write_bytes(data)

    monkeypatch.setattr(mnist, "download_and_extract_archive", download)
    train, test = dataset_loader(name=name, data_path=tmp_path, dataset_mirror=mirror)
    assert requests == [(f"{mirror}/{filename}", filename, md5) for filename, md5 in original.resources]
    assert len(train.dataset) == len(test.dataset) == 2
    assert tuple(original.mirrors) == original_mirrors

    requests.clear()
    _, cached = dataset_loader(name=name, data_path=tmp_path)
    images, labels = next(iter(cached))
    assert images.shape == (2, 784)
    assert labels.tolist() == [0, 1]
    assert not requests


@pytest.mark.parametrize("mirror", ["", "/relative", "file:///data", "https://data.example/?key=abc"])
def test_mirror_requires_a_directory_url(mirror, dataset_loader, tmp_path):
    with pytest.raises(ValueError, match=r"HTTP\(S\) directory URL"):
        dataset_loader(name="kmnist", data_path=tmp_path, dataset_mirror=mirror)
