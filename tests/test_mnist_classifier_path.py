"""The MNIST pipeline can keep classifier artifacts separate from QVAE output."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


@pytest.mark.parametrize("mode", ["default", "separate", "disabled"])
def test_classifier_save_path(mode, tmp_path, monkeypatch):
    """Only an omitted classifier path should inherit the pipeline directory."""
    pytest.importorskip("sklearn")
    pytest.importorskip("tqdm")
    root = Path(__file__).resolve().parents[1] / "example/qvae_mnist"
    monkeypatch.syspath_prepend(str(root))
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name.split(".")[0] in {"model", "downstream"}:
                sys.modules.pop(name)
        # Pipeline construction needs neither training nor plotting.
        sys.modules["trainer"] = SimpleNamespace(Trainer=None)
        sys.modules["utils.helpers"] = SimpleNamespace(plot_training_curves=None)
        config_cls = importlib.import_module("model").Config
        downstream = importlib.import_module("downstream")

    output = tmp_path / "qvae"
    kwargs = {"device": "cpu", "batch_size_mlp": 7}
    if mode != "default":
        kwargs["save_path"] = tmp_path / "classifier" if mode == "separate" else None
    original = kwargs.copy()
    config = config_cls(output_dir=output, classifier_kwargs=kwargs)
    with torch.random.fork_rng(devices=[]):
        pipeline = downstream.get_full_pipeline(config)

    classifier = pipeline.named_steps["classifier"]
    assert classifier.save_path == original.get("save_path", output)
    assert classifier.batch_size == 7
    assert config.output_dir == output
    assert config.classifier_kwargs == original
