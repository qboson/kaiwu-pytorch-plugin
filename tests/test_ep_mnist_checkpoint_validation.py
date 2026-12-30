"""EP MNIST must reject invalid evaluation checkpoints before training."""

import os
import subprocess
import sys


def test_invalid_evaluation_checkpoint_is_rejected_before_any_run_setup():
    """An explicit evaluation request must never fall through to training."""
    script = r'''
import importlib.util
import sys
import tempfile
import types
from pathlib import Path

import torch

root = Path(sys.argv[1])

def install_module(name, **attributes):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module

install_module("torchvision")
install_module("torchvision.datasets", MNIST=object)
install_module("kaiwu")
install_module("kaiwu.classical", SimulatedAnnealingOptimizer=object)
install_module(
    "kaiwu.torch_plugin",
    EPConv2d=object,
    EPLinear=object,
    EquilibriumPropagation=object,
)

spec = importlib.util.spec_from_file_location(
    "ep_mnist_entry", root / "example/ep_mnist/train_mnist.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

for payload in (None, {"state_dict": {}}):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "invalid.pt"
        torch.save(payload, path)
        output = Path(directory) / "evaluation"
        module._train = lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("invalid evaluation fell through to training")
        )
        try:
            sys.argv = [
                "train_mnist",
                "--evaluate",
                str(path),
                "--output-dir",
                str(output),
            ]
            module.main()
        except ValueError as error:
            assert "checkpoint" in str(error)
        else:
            raise AssertionError("invalid checkpoint was accepted")
        assert not output.exists()
'''
    root = os.path.dirname(os.path.dirname(__file__))
    result = subprocess.run(
        [sys.executable, "-c", script, root],
        cwd=root,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
