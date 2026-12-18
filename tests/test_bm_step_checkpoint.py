"""An interrupted BM save must not destroy a previously readable step."""
import importlib.util
import os
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("failure", ["write", "replace", None])
def test_retry_same_step(tmp_path, monkeypatch, failure):
    path = Path(__file__).resolve().parents[1] / "example/bm_generation/saver.py"
    spec = importlib.util.spec_from_file_location("generation_saver", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    saver = example.Saver(tmp_path)
    step = tmp_path / "rbm_model0.pth"
    saver.save_info(torch.tensor([1]), tmp_path, 0, 0.0)

    def broken_save(_model, target):
        if hasattr(target, "write"):
            target.write(b"incomplete")
        else:
            Path(target).write_bytes(b"incomplete")
        raise OSError("interrupted")

    def broken_replace(*_args):
        raise OSError("interrupted")

    if failure:
        with monkeypatch.context() as patch:
            if failure == "write":
                patch.setattr(torch, "save", broken_save)
            else:
                patch.setattr(os, "replace", broken_replace)
            with pytest.raises(OSError, match="interrupted"):
                saver.save_info(torch.tensor([2]), tmp_path, 0, 0.0)
    else:
        saver.save_info(torch.tensor([2]), tmp_path, 0, 0.0)
    assert torch.load(step, weights_only=True).item() == (1 if failure else 2)
    assert list(tmp_path.iterdir()) == [step]
