"""Select Fourier frequencies without selecting sine and cosine separately."""

import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


def harmonic_features(time, frequencies):
    """Return (samples, frequency groups, phase components)."""
    angles = 2 * torch.pi * time[:, None] * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1)


def signal(time):
    """Synthetic signal with unknown-to-the-selector phases and frequencies."""
    return (2 * torch.pi * 2 * time + 0.6).sin() + 0.8 * (2 * torch.pi * 5 * time - 0.3).cos()


def run_example():
    """Fit on one time grid and score the selected groups on an interleaved grid."""
    time = torch.arange(64, dtype=torch.float64) / 64
    frequencies = torch.arange(1, 9)
    train = harmonic_features(time, frequencies)
    target = signal(time)[:, None]
    readout = nn.Sequential(nn.Flatten(), nn.Linear(2 * len(frequencies), 1, bias=False)).double()
    with torch.no_grad():
        readout[1].weight.copy_(torch.linalg.lstsq(train.flatten(1), target).solution.T)

    selector = FeatureSelectionWrapper(
        readout, feature_dim=len(frequencies), input_feature_axis=1,
        lambda_reg=0.05, solver="local_search",
    ).double()
    selector.update_mask([(train, target)], nn.MSELoss())
    test_time = time + 0.5 / len(time)
    with torch.no_grad():
        prediction = selector(harmonic_features(test_time, frequencies))
        rmse = (prediction.squeeze(1) - signal(test_time)).square().mean().sqrt().item()
    return frequencies[selector.selected_indices().tolist()].tolist(), rmse


if __name__ == "__main__":
    selected, error = run_example()
    print(f"Selected frequencies (cycles per unit time): {selected}")
    print(f"Held-out RMSE: {error:.3g}")
