"""Offline checks for channel-wise AIFS on image tensors."""

from itertools import combinations
from pathlib import Path
import runpy

import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


EXAMPLE = Path(__file__).resolve().parents[1] / "example/feature_selection/spectral_bands.py"


def test_band_selection_matches_calibration_reference():
    """Verify the actual local solver on the fixed synthetic scenes."""
    example = runpy.run_path(str(EXAMPLE))
    report = example["run"]()
    assert report["selected_bands"] == report["best_calibration_pair"] == [1, 4]
    assert report["calibration_mse_gap"] == 0
    assert report["test_mse_selected"] < 0.02
    assert report["test_mse_selected"] < report["test_mse_mean_over_pairs"]


def test_full_mask_curvature_predicts_every_two_band_loss():
    """For a fixed linear readout, the quadratic Taylor expansion is exact."""
    example = runpy.run_path(str(EXAMPLE))
    scenes = example["scenes"]
    model = example["BandReadout"](*scenes(seed=3))
    images, target = scenes(seed=4)
    bands = images.size(1)
    selector = FeatureSelectionWrapper(model, feature_dim=bands, input_feature_axis=1)
    loss = nn.MSELoss()
    gradient, hessian = selector.compute_mask_derivatives([(images, target)], loss)
    reference = example["pair_losses"](model, images, target)
    assert set(reference) == set(combinations(range(bands), 2))
    baseline = loss(model(images), target)
    for pair, measured in reference.items():
        delta = -torch.ones(bands, dtype=images.dtype)
        delta[list(pair)] = 0
        predicted = baseline + torch.as_tensor(gradient) @ delta
        predicted += 0.5 * delta @ torch.as_tensor(hessian) @ delta
        torch.testing.assert_close(predicted, baseline.new_tensor(measured), atol=1e-10, rtol=0)
