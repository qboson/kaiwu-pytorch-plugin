"""Check the QVAE notebook's FID device choice without training or downloading weights."""

import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_fid_uses_trainer_device_even_when_cuda_is_available(tmp_path, device):
    """CUDA availability alone must not override a CPU run or a specific GPU."""
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/train_qvae.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = ("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    evaluation, = (source for source in cells if "evaluate_qvae_fid(" in source)
    script = tmp_path / "evaluate.py"
    script.write_text(evaluation, encoding="utf-8")

    trainer = SimpleNamespace(
        model=SimpleNamespace(dist_beta=10.0), device=device, output_dir=tmp_path, test_loader=[]
    )
    images = SimpleNamespace(shape=(2, 784))
    evaluate = Mock(return_value=0.0)
    runpy.run_path(str(script), init_globals={
        "trainer_qvae": trainer,
        "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
        "generate_qvae_images": Mock(return_value=(images, tmp_path / "generated_x.png")),
        "get_real_images": Mock(return_value=images),
        "generate_qvae_samples": Mock(return_value=images),
        "evaluate_qvae_fid": evaluate,
    })

    evaluate.assert_called_once()
    assert evaluate.call_args.kwargs["device"] == trainer.device
