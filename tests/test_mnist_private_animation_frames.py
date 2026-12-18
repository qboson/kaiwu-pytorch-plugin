"""Only this run's intermediate t-SNE frames belong to the trainer."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def trainer_module(monkeypatch):
    pytest.importorskip("seaborn")
    root = Path(__file__).resolve().parents[1] / "example/qvae_mnist"
    # The trainer only needs the plotting functions for these tests.
    for name in ("model", "utils.loadMNIST", "utils.helpers", "utils.logging",
                 "utils.exception", "offline_mnist.model_tuner"):
        monkeypatch.setitem(sys.modules, name, Mock())
    spec = importlib.util.spec_from_file_location(
        "offline_mnist.trainer", root / "trainer/trainer.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fail", [False, True])
def test_animation_cleanup_preserves_unrelated_files(trainer_module, tmp_path, fail):
    old_dir = tmp_path / "temp_tsne_frames"
    old_dir.mkdir()
    note = old_dir / "notes.txt"
    note.write_text("other run")
    config = SimpleNamespace(type="QVAE", use_cuda=False, output_dir=tmp_path, num_epochs=10)
    trainer = trainer_module.Trainer(config)
    trainer.test_loader = [(None, torch.tensor([0, 1]))]
    trainer.tuner = Mock()
    trainer.tuner.train.return_value = 0.1
    trainer.tuner.test.return_value = (0.2, None, None, None)
    for name in ("_setup_data", "_create_model", "_setup_tuner",
                 "_save_reconstruction", "_plot_training_curve"):
        setattr(trainer, name, Mock())
    frames = []

    def render(**kwargs):
        path = Path(kwargs["save_path"])
        path.write_bytes(b"frame")
        frames.append(path)
        return None, str(path), None

    def encode(paths, output_path):
        assert output_path == tmp_path
        assert list(map(Path, paths)) == frames
        assert all(path.is_file() for path in frames)
        if fail:
            raise OSError("encoding failed")

    trainer_module.t_SNE = render
    trainer_module.create_tsne_animation = encode
    if fail:
        with pytest.raises(OSError, match="encoding failed"):
            trainer.train(generate_animation=True, tsne_interval=5)
    else:
        trainer.train(generate_animation=True, tsne_interval=5)
    assert len(frames) == 2
    assert note.read_text() == "other run"
    assert not any(path.parent.exists() for path in frames)
    assert list(tmp_path.iterdir()) == [old_dir]
