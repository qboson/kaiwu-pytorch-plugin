"""Select two sensor bands for a pixel-wise regression task on CPU.

Run after installing the project. All scenes are synthetic. The local solver
does not need an SDK license, a network connection or a hardware backend.
"""

from itertools import combinations
import json
from statistics import mean

import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


def scenes(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Make independent scenes with two complementary measurements per pixel."""
    rng = torch.Generator().manual_seed(seed)
    images = torch.randn(12, 6, 8, 9, generator=rng, dtype=torch.float64)
    # Detector bands 1 and 4 see the same background but opposite contrasts.
    # The remaining bands are independent distractors.
    contrast, background = torch.randn(2, 12, 1, 8, 9, generator=rng, dtype=images.dtype)
    images[:, 1:2] = background + contrast + 0.1 * images[:, 1:2]
    images[:, 4:5] = background - contrast + 0.1 * images[:, 4:5]
    return images, contrast


class BandReadout(nn.Module):
    """Fit one shared linear readout on training pixels, then freeze it."""

    def __init__(self, images: torch.Tensor, target: torch.Tensor):
        super().__init__()
        pixels = images.movedim(1, -1).reshape(-1, images.size(1))
        weights = torch.linalg.lstsq(pixels, target.reshape(-1, 1)).solution
        self.register_buffer("weights", weights.reshape(1, -1, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return one contrast estimate per pixel without pooling the image."""
        return (images * self.weights).sum(dim=1, keepdim=True)


@torch.no_grad()
def pair_losses(model, images, target):
    """Check every two-band choice independently of the AIFS mask and solver."""
    losses = {}
    for pair in combinations(range(images.size(1)), 2):
        masked = torch.zeros_like(images)
        masked[:, pair] = images[:, pair]
        losses[pair] = nn.functional.mse_loss(model(masked), target).item()
    return losses


def run() -> dict:
    """Fit, select and evaluate on separate sets of whole scenes."""
    model = BandReadout(*scenes(seed=0))
    calibration = scenes(seed=1)
    selector = FeatureSelectionWrapper(
        model,
        feature_dim=calibration[0].size(1),
        input_feature_axis=1,
        min_selected_features=2,
        max_selected_features=2,
        solver="local_search",
    )
    loss = nn.MSELoss()
    selector.update_mask([calibration], loss, hessian_mode="full")
    selected = tuple(selector.selected_indices().tolist())
    reference = pair_losses(model, *calibration)
    best = min(reference, key=reference.get)

    images, target = scenes(seed=2)
    with torch.no_grad():
        return {
            "selected_bands": list(selected),
            "best_calibration_pair": list(best),
            "calibration_mse_gap": reference[selected] - reference[best],
            "test_mse_all_bands": loss(model(images), target).item(),
            "test_mse_selected": loss(selector(images), target).item(),
            "test_mse_mean_over_pairs": mean(pair_losses(model, images, target).values()),
        }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
