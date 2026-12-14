"""The MNIST pipeline configuration exposes the model it can construct."""

from pathlib import Path
import runpy

import pytest


def test_mnist_config_directs_cell_models_to_the_separate_example():
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/model/config.py"
    config = runpy.run_path(str(path))["Config"]

    assert config("QVAE").type == "QVAE"
    with pytest.raises(ValueError, match="example/qvae_cell"):
        config("CellQVAE")
