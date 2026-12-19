"""Regression for independent histories when a QVAE trainer is reused."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap


def test_retraining_returns_independent_histories(tmp_path):
    """Two real CPU training runs retain separate results and artifacts."""
    root = Path(__file__).resolve().parents[1]
    script = textwrap.dedent(
        """
        import json
        import sys
        from itertools import product
        from pathlib import Path
        from types import ModuleType

        import numpy as np
        import pytest
        import torch
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        root, output = Path(sys.argv[1]), Path(sys.argv[2])
        sys.path.insert(0, str(root / "example/qvae_mnist"))
        torch.set_num_threads(1)
        torch.manual_seed(17)

        # These optional imports are unused by the custom-data training path.
        def stub(name, **attrs):
            module = ModuleType(name)
            for key, value in attrs.items():
                setattr(module, key, value)
            sys.modules[name] = module
            return module

        stub("gif", frame=lambda function: function)
        stub("imageio")
        transforms = stub("torchvision.transforms")
        datasets = stub("torchvision.datasets", MNIST=object, FashionMNIST=object, KMNIST=object)
        stub("torchvision", transforms=transforms, datasets=datasets)
        fid = stub("torchmetrics.image.fid", FrechetInceptionDistance=object)
        image = stub("torchmetrics.image", fid=fid)
        stub("torchmetrics", image=image)

        import model.model as model_module
        from model import Config
        from trainer.trainer import Trainer, ModelTuner

        class ExactSampler:
            def __init__(self, **kwargs):
                pass

            def solve(self, matrix):
                spins = np.array(list(product((-1., 1.), repeat=len(matrix) - 1)))
                states = np.column_stack((spins, np.ones(len(spins))))
                scores = np.einsum("bi,ij,bj->b", states, matrix, states)
                return states[np.argsort(-scores)[:2]]

        model_module.SimulatedAnnealingOptimizer = ExactSampler
        plt.show = lambda: None
        config = Config(num_epochs=10, output_dir=str(output), batch_size=16,
                        encoder_hidden_nodes=[4], decoder_hidden_nodes=[4],
                        classifier_kwargs={"hidden_dims": [8]},
                        num_latent_units=2, dist_beta=.5, kl_beta=.01, use_cuda=False)
        rng = np.random.default_rng(17)
        train = (rng.uniform(.1, .9, (40, 784)).astype(np.float32), np.arange(40) % 2)
        test = (rng.uniform(.1, .9, (10, 784)).astype(np.float32), np.arange(10) % 2)
        trainer = Trainer(config, custom_train_data=train, custom_test_data=test)

        def read_results():
            trainer.save_results()
            return json.loads((output / "results.json").read_text())

        def check_artifacts(model, train_losses, test_losses):
            assert (output / "qvae_training_curve.png").stat().st_size > 0
            train_line, test_line = plt.gca().get_lines()
            np.testing.assert_array_equal(train_line.get_ydata(), train_losses)
            np.testing.assert_array_equal(test_line.get_ydata(), test_losses)
            plt.close("all")
            weights = torch.load(output / "model_final_QVAE.pt", map_location="cpu",
                                 weights_only=True)
            torch.testing.assert_close(weights, model.state_dict(), rtol=0, atol=0)

        # Before training, save_results still uses the caller's current settings.
        config.num_epochs = 11
        initial = read_results()
        assert initial["config"]["num_epochs"] == 11
        assert initial["train_losses"] == initial["test_losses"] == []
        config.num_epochs = 10
        first_model, first_train, first_test = trainer.train()
        check_artifacts(first_model, first_train, first_test)
        snapshot = (list(first_train), list(first_test))
        first = read_results()
        assert (first["train_losses"], first["test_losses"]) == snapshot
        assert first["config"]["activation_fct"] == "ReLU"
        assert first["config"]["num_epochs"] == 10

        # Editing the next run in place must not relabel the previous losses.
        config.name = "fashion-mnist"
        config.num_epochs = 12
        config.encoder_hidden_nodes[0] = 6
        config.classifier_kwargs["hidden_dims"][0] = 16
        config.activation_fct = torch.nn.Tanh()
        assert read_results() == first

        config.lr = -0.001
        with pytest.raises(ValueError, match="learning rate"):
            trainer.train()
        assert read_results() == first

        config.lr = 0.001
        # Interrupt the second evaluation after a real successful first epoch.
        evaluate = ModelTuner.test
        def interrupt_second(tuner):
            if trainer.test_losses:
                raise RuntimeError("evaluation interrupted")
            return evaluate(tuner)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ModelTuner, "test", interrupt_second)
            with pytest.raises(RuntimeError, match="evaluation interrupted"):
                trainer.train()
        partial = read_results()
        assert len(partial["train_losses"]) == len(partial["test_losses"]) == 1
        plt.close("all")

        second_model, second_train, second_test = trainer.train()
        check_artifacts(second_model, second_train, second_test)
        config.num_epochs = 20
        saved = read_results()

        assert first_model is not second_model
        assert len(first_train) == len(first_test) == 10
        assert len(second_train) == len(second_test) == 12
        assert first_train is not second_train and first_test is not second_test
        assert (first_train, first_test) == snapshot
        assert saved["config"]["name"] == "fashion-mnist"
        assert saved["config"]["num_epochs"] == 12
        assert saved["config"]["lr"] == 0.001
        assert saved["config"]["encoder_hidden_nodes"] == [6]
        assert saved["config"]["classifier_kwargs"]["hidden_dims"] == [16]
        assert saved["config"]["activation_fct"] == "Tanh"
        assert saved["train_losses"] == second_train
        assert saved["test_losses"] == second_test
        assert np.isfinite(second_train + second_test).all()
        """
    )
    env = {**os.environ, "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [sys.executable, "-c", script, str(root), str(tmp_path)],
        cwd=tmp_path, capture_output=True, text=True, env=env, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
