"""Regression tests for torch.func.vmap compatibility in GBRBM inference helpers."""

import torch

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


def test_gbrbm_infer_and_positive_phase_support_vmap():
    """infer_from_gaussian, infer_from_bernoulli, and positive_phase_energy_expectation support vmap."""
    torch.manual_seed(0)
    bm = GaussianBernoulliRestrictedBoltzmannMachine(
        3, 2, device=torch.device("cpu")
    )
    xs = torch.randn(4, 2, 3)
    hs = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 1.0], [0.0, 0.0]],
            [[0.0, 1.0], [1.0, 0.0]],
            [[0.0, 0.0], [1.0, 1.0]],
        ]
    )

    vmapped_gauss = torch.func.vmap(
        lambda x: bm.infer_from_gaussian(x, binarize=False)
    )(xs)
    expected_gauss = torch.stack(
        [bm.infer_from_gaussian(x, binarize=False) for x in xs]
    )
    torch.testing.assert_close(vmapped_gauss, expected_gauss)

    vmapped_bin = torch.func.vmap(
        lambda x: bm.infer_from_gaussian(x, binarize=True, no_random=True)
    )(xs)
    expected_bin = torch.stack(
        [bm.infer_from_gaussian(x, binarize=True, no_random=True) for x in xs]
    )
    torch.testing.assert_close(vmapped_bin, expected_bin)

    vmapped_bern = torch.func.vmap(
        lambda h: bm.infer_from_bernoulli(h, no_random=True)
    )(hs)
    expected_bern = torch.stack(
        [bm.infer_from_bernoulli(h, no_random=True) for h in hs]
    )
    torch.testing.assert_close(vmapped_bern, expected_bern)

    vmapped_energy = torch.func.vmap(bm.positive_phase_energy_expectation)(xs)
    expected_energy = torch.stack(
        [bm.positive_phase_energy_expectation(x) for x in xs]
    )
    torch.testing.assert_close(vmapped_energy, expected_energy)
