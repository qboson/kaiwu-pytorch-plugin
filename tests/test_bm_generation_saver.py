"""The first checkpoint can be saved into a new output directory."""

from pathlib import Path
import runpy

import torch


def test_saver_creates_checkpoint_parents_and_reuses_them(tmp_path):
    script = Path(__file__).resolve().parents[1] / "example/bm_generation/saver.py"
    saver = runpy.run_path(str(script))["Saver"](log_path=tmp_path / "logs")
    output = tmp_path / "experiment" / "checkpoints"
    state = {"weight": torch.arange(3)}

    for step in (0, 10):
        saver.save_info(state, output, step, 0.0)
        path = output / f"rbm_model{step}.pth"
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        torch.testing.assert_close(loaded["weight"], state["weight"])
