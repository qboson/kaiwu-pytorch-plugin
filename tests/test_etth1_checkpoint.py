"""Exercise checkpoint publication through the ETTh1 training entry point."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import pytest
import torch


@pytest.mark.parametrize("write_fails", [False, True])
def test_training_checkpoint_preserves_previous_file_on_failure(
    tmp_path, monkeypatch, write_fails: bool
) -> None:
    """A failed save leaves a usable checkpoint and no staging file."""
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/simple_train_example.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = spec_from_file_location("etth1_training_example", path)
    assert spec and spec.loader
    example = module_from_spec(spec)
    spec.loader.exec_module(example)

    checkpoint = tmp_path / "forecast.pt"
    torch.save({"state_dict": {"old_weight": torch.tensor(7.0)}, "sampler": "anderson"}, checkpoint)
    original = checkpoint.read_bytes()

    history = torch.arange(192, dtype=torch.float32).reshape(1, 96, 2) / 192
    batch = [(history, history.clone())]
    monkeypatch.setattr(
        example, "build_loaders", lambda _: dict.fromkeys(("train", "val", "test"), batch)
    )
    monkeypatch.setattr(
        sys, "argv", [
            str(path), "--checkpoint", str(checkpoint), "--sampler", "anderson",
            "--epochs", "1", "--max-train-batches", "1",
        ]
    )

    if write_fails:
        def interrupted_save(_payload, destination):
            if hasattr(destination, "write"):
                destination.write(b"partial archive")
            else:
                Path(destination).write_bytes(b"partial archive")
            raise OSError("simulated checkpoint write failure")

        with monkeypatch.context() as patch:
            patch.setattr(example.torch, "save", interrupted_save)
            with pytest.raises(OSError, match="simulated checkpoint write failure"):
                example.main()
        assert checkpoint.read_bytes() == original
    else:
        example.main()
        restored = torch.load(checkpoint, weights_only=True)
        assert "embed.weight" in restored["state_dict"]
        assert restored["sampler"] == "anderson"

    assert list(tmp_path.iterdir()) == [checkpoint]
