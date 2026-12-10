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
        import torch
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        root, output = Path(sys.argv[1]), Path(sys.argv[2])
        sys.path.insert(0, str(root / "example/qvae_mnist"))
        torch.set_num_threads(1)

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
        from trainer.trainer import Trainer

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
                        num_latent_units=2, dist_beta=.5, kl_beta=.01, use_cuda=False)
        rng = np.random.default_rng(17)
        train = (rng.uniform(.1, .9, (40, 784)).astype(np.float32), np.arange(40) % 2)
        test = (rng.uniform(.1, .9, (10, 784)).astype(np.float32), np.arange(10) % 2)
        trainer = Trainer(config, custom_train_data=train, custom_test_data=test)
        first_model, first_train, first_test = trainer.train()
        snapshot = (list(first_train), list(first_test))
        second_model, second_train, second_test = trainer.train()
        trainer.save_results()
        saved = json.loads((output / "results.json").read_text())

        assert first_model is not second_model
        assert len(first_train) == len(first_test) == 10
        assert len(second_train) == len(second_test) == 10
        assert first_train is not second_train and first_test is not second_test
        assert (first_train, first_test) == snapshot
        assert saved["config"]["num_epochs"] == 10
        assert saved["train_losses"] == second_train
        assert saved["test_losses"] == second_test
        assert np.isfinite(second_train + second_test).all()
        assert (output / "qvae_training_curve.png").is_file()
        assert (output / "model_final_QVAE.pt").is_file()
        plt.close("all")
        """
    )
    env = {**os.environ, "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [sys.executable, "-c", script, str(root), str(tmp_path)],
        cwd=tmp_path, capture_output=True, text=True, env=env, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
