"""The MNIST tuner preserves existing checkpoints after interrupted saves."""

import os
from pathlib import Path
import runpy
import shutil
import stat
import sys
from unittest.mock import Mock

import pytest
import torch
from torch import nn


@pytest.fixture
def model_tuner(monkeypatch):
    example = Path(__file__).resolve().parents[1] / "example" / "qvae_mnist"
    module_names = ("utils", "utils.logging", "utils.exception")
    with monkeypatch.context() as imports:
        imports.syspath_prepend(str(example))
        for name in module_names:
            imports.delitem(sys.modules, name, raising=False)
        try:
            return runpy.run_path(str(example / "trainer" / "model_tuner.py"))["ModelTuner"]()
        finally:
            for name in module_names:
                sys.modules.pop(name, None)


@pytest.mark.parametrize(
    ("save_name", "filename", "key"),
    [("save_model", "model_resume.pt", "weight"), ("save_rbm", "rbm_resume.pt", "couplings")],
)
def test_failed_tuner_save_preserves_previous_checkpoint(
    tmp_path, monkeypatch, model_tuner, save_name, filename, key
):
    model = nn.Linear(2, 1, bias=False)
    original = torch.ones_like(model.weight)
    updated = torch.zeros_like(model.weight)
    with torch.no_grad():
        model.weight.copy_(original)
    model.prior = {"couplings": original}
    model_tuner.register_model(model)
    model_tuner.outpath = tmp_path
    save = getattr(model_tuner, save_name)
    checkpoint = tmp_path / filename

    save("resume")
    saved_bytes = checkpoint.read_bytes()
    assert torch.equal(torch.load(checkpoint, weights_only=True)[key], original)

    with torch.no_grad():
        model.weight.copy_(updated)
    model.prior = {"couplings": updated}

    def interrupted_save(_payload, stream):
        stream.write(b"incomplete checkpoint")
        stream.flush()
        raise OSError("simulated interrupted write")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", interrupted_save)
        with pytest.raises(OSError, match="simulated interrupted write"):
            save("resume")

    assert checkpoint.read_bytes() == saved_bytes
    assert list(tmp_path.iterdir()) == [checkpoint]

    save("resume")
    assert torch.equal(torch.load(checkpoint, weights_only=True)[key], updated)
    assert list(tmp_path.iterdir()) == [checkpoint]


def test_checkpoint_replacement_preserves_mode(tmp_path, monkeypatch, model_tuner):
    model = nn.Linear(2, 1, bias=False)
    model_tuner.register_model(model)
    model_tuner.outpath = tmp_path
    checkpoint = tmp_path / "model_resume.pt"
    model_tuner.save_model("resume")
    if os.name == "posix":
        checkpoint.chmod(0o600)
    expected_mode = stat.S_IMODE(checkpoint.stat().st_mode)
    with torch.no_grad():
        model.weight.fill_(2.0)

    copy_mode = Mock(wraps=shutil.copymode)
    monkeypatch.setattr(shutil, "copymode", copy_mode)
    model_tuner.save_model("resume")

    copy_mode.assert_called_once()
    original, staged = map(Path, copy_mode.call_args.args)
    assert original == checkpoint.resolve()
    assert staged.parent.parent == original.parent
    assert stat.S_IMODE(checkpoint.stat().st_mode) == expected_mode
    assert torch.equal(torch.load(checkpoint, weights_only=True)["weight"], model.weight)
