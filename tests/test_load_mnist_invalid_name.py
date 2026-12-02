"""Regression test for invalid QVAE MNIST dataset names."""

import importlib.util
from pathlib import Path

import pytest


_MODULE_PATH = (
    Path(__file__).parent.parent
    / "example"
    / "qvae_mnist"
    / "utils"
    / "loadMNIST.py"
)
_SPEC = importlib.util.spec_from_file_location("qvae_load_mnist", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_unknown_dataset_name_lists_supported_choices():
    """Reject a typo before downloading data and report valid dataset names."""
    with pytest.raises(ValueError) as error:
        _MODULE.loadMNIST(name="mnist2")

    assert str(error.value) == (
        "Unsupported dataset 'mnist2'. Choose from: fashion-mnist, kmnist, mnist"
    )
