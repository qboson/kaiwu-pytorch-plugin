import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
TRAINER_DIR = ROOT / "example" / "qvae_mnist" / "trainer"


def test_retraining_keeps_histories_run_scoped_and_saves_latest_run():
    package_name = "qvae_issue2189_trainer"
    package = types.ModuleType(package_name)
    package.__path__ = [os.fspath(TRAINER_DIR)]
    model = types.ModuleType("model")
    model.Config = model.FeatureExtractor = model.MnistQVAE = type("Stub", (), {})
    utils = types.ModuleType("utils")
    utils.__path__ = []
    load_mnist = types.ModuleType("utils.loadMNIST")
    load_mnist.loadMNIST = lambda **_kwargs: None
    helpers = types.ModuleType("utils.helpers")
    for name in ("plot_MNIST_output", "t_SNE", "create_tsne_animation"):
        setattr(helpers, name, lambda *_args, **_kwargs: None)
    logging_module = types.ModuleType("utils.logging")
    logging_module.get_logger = logging.getLogger
    exceptions = types.ModuleType("utils.exception")
    exceptions.ValueError, exceptions.BuildError = ValueError, RuntimeError
    tuner_module = types.ModuleType(f"{package_name}.model_tuner")
    tuner_module.ModelTuner = type("ModelTuner", (), {})
    stubs = {
        package_name: package,
        f"{package_name}.model_tuner": tuner_module,
        "model": model, "utils": utils, "utils.loadMNIST": load_mnist,
        "utils.helpers": helpers, "utils.logging": logging_module,
        "utils.exception": exceptions, "pandas": types.ModuleType("pandas"),
        "matplotlib": types.ModuleType("matplotlib"),
        "matplotlib.pyplot": types.ModuleType("matplotlib.pyplot"),
        "seaborn": types.ModuleType("seaborn"),
        "tqdm": types.ModuleType("tqdm"),
    }
    stubs["tqdm"].tqdm = lambda values, **_kwargs: values
    spec = importlib.util.spec_from_file_location(
        f"{package_name}.trainer", TRAINER_DIR / "trainer.py",

    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    Trainer = module.Trainer

    class Progress:
        def __init__(self, values):
            self.values = values
        def __iter__(self):
            return iter(self.values)
        def set_description(self, *_args):
            pass

    module.tqdm = lambda values, **_kwargs: Progress(values)

    class FakeModel:
        pass

    class FakeTuner:
        def __init__(self, run):
            self.run = run
        def train(self, epoch):
            return self.run * 100 + epoch
        def test(self):
            return torch.tensor(float(self.run)), None, None, None
        def save_model(self, **_kwargs):
            pass

    with tempfile.TemporaryDirectory() as output_dir:
        config = types.SimpleNamespace(
            type="QVAE", use_cuda=False, output_dir=output_dir, num_epochs=10,
        )
        trainer = Trainer(config)
        loader = [(torch.zeros(1, 1), torch.zeros(1, dtype=torch.long))]
        trainer._setup_data = lambda: setattr(trainer, "test_loader", loader)
        trainer._create_model = lambda: setattr(trainer, "model", FakeModel())
        runs = iter((1, 2))
        trainer._setup_tuner = lambda: setattr(trainer, "tuner", FakeTuner(next(runs)))
        trainer._save_reconstruction = lambda *_args: None
        trainer._plot_training_curve = lambda: None

        first_model, first_train, first_test = trainer.train()
        snapshots = list(first_train), list(first_test)
        second_model, second_train, second_test = trainer.train()

        assert first_model is not second_model
        assert first_train == snapshots[0] == list(range(101, 111))
        assert first_test == snapshots[1] == [1.0] * 10
        assert second_train == list(range(201, 211))
        assert second_test == [2.0] * 10
        assert first_train is not second_train and first_test is not second_test

        trainer.save_results()
        saved = json.loads((Path(output_dir) / "results.json").read_text())
        assert saved["train_losses"] == second_train
        assert saved["test_losses"] == second_test
        assert len(saved["train_losses"]) == config.num_epochs
        assert len(saved["test_losses"]) == config.num_epochs
