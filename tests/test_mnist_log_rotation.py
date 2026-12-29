"""Test actual file rotation with multiple components, away from the run directory."""
import importlib.util
import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from uuid import uuid4


def test_training_components_follow_rotation(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/logging.py"
    spec = importlib.util.spec_from_file_location("training_logging", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(tmp_path)
    module.FORMATTER = logging.Formatter("%(message)s")
    root = uuid4().hex
    trainer = module.get_logger(root + ".trainer")
    module.LOG_FILE = "./training.log"
    tuner = module.get_logger(root + ".tuner")
    module.LOG_FILE = "another.log"
    other = module.get_logger(root + ".other")
    loggers = trainer, tuner, other
    handlers = {handler for logger in loggers for handler in logger.handlers}
    try:
        trainer.info("epoch")
        tuner.info("trial")
        file_handler = next(h for h in trainer.handlers if isinstance(h, TimedRotatingFileHandler))
        file_handler.doRollover()
        trainer.info("loss")
        module.get_logger(tuner.name).info("score")
        other.info("separate")
        assert (tmp_path / "training.log").read_text().splitlines() == ["loss", "score"]
        archive, = tmp_path.glob("training.log.*")
        assert archive.read_text().splitlines() == ["epoch", "trial"]
        assert (tmp_path / "another.log").read_text().splitlines() == ["separate"]
    finally:
        for logger in loggers:
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
        for handler in handlers:
            handler.close()
