"""MNIST training logs retain Unicode paths on non-UTF-8 systems."""

import io
import logging
from pathlib import Path
import runpy


def test_training_log_preserves_unicode_across_rollover(monkeypatch, tmp_path):
    """Simulate a legacy text default without changing the process locale."""
    source = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/logging.py"
    factory = runpy.run_path(str(source))["get_file_handler"]
    monkeypatch.chdir(tmp_path)
    with monkeypatch.context() as local:
        local.setattr(io, "text_encoding", lambda encoding, *args: encoding or "cp1252")
        handler = factory()

    logger = logging.Logger("mnist.training", level=logging.INFO)
    logger.addHandler(handler)
    path = tmp_path / "training.log"
    try:
        logger.info("Results saved to %s", "output/\u8bad\u7ec3")
        assert "output/\u8bad\u7ec3" in path.read_text(encoding="utf-8")
        handler.doRollover()
        logger.info("Results saved to %s", "output/\u6d4b\u8bd5")
        assert "output/\u6d4b\u8bd5" in path.read_text(encoding="utf-8")
    finally:
        logger.removeHandler(handler)
        handler.close()
