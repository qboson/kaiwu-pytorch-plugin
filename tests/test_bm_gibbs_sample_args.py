# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for mutually exclusive arguments in BoltzmannMachine.gibbs_sample."""

import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine


def _make_bm(num_nodes: int = 4) -> BoltzmannMachine:
    """Create a deterministic CPU BoltzmannMachine for Gibbs sampling tests."""
    torch.manual_seed(0)
    return BoltzmannMachine(num_nodes=num_nodes, device=torch.device("cpu"))


@pytest.mark.parametrize(
    ("s_visible", "num_sample"),
    [
        (torch.zeros(1, 3), 50),
        (torch.ones(2, 2), 2),
        (torch.ones(1, 2), 0),
        (torch.ones(1, 2), False),
        (torch.ones(1, 2), -1),
        (torch.zeros(0, 2), 4),
        (torch.ones(3, 4), 1),
    ],
)
def test_gibbs_sample_rejects_both_s_visible_and_num_sample(s_visible, num_sample):
    """Passing both s_visible and num_sample must raise ValueError without advancing RNG."""
    bm = _make_bm(num_nodes=4)
    rng_before = torch.get_rng_state()

    with pytest.raises(ValueError, match="s_visible.*num_sample.*not both"):
        bm.gibbs_sample(num_steps=1, s_visible=s_visible, num_sample=num_sample)

    assert torch.equal(torch.get_rng_state(), rng_before)


def test_gibbs_sample_rejects_both_via_positional_and_default_num_steps():
    """Mutual exclusion applies across positional args, default num_steps, and num_steps=0."""
    bm = _make_bm(num_nodes=4)
    s_visible = torch.ones(2, 2)

    with pytest.raises(ValueError, match="s_visible.*num_sample.*not both"):
        bm.gibbs_sample(5, s_visible, 10)
    with pytest.raises(ValueError, match="s_visible.*num_sample.*not both"):
        bm.gibbs_sample(s_visible=s_visible, num_sample=10)
    with pytest.raises(ValueError, match="s_visible.*num_sample.*not both"):
        bm.gibbs_sample(0, s_visible=s_visible, num_sample=2)


def test_gibbs_sample_still_rejects_neither_provided():
    """Omitting both s_visible and num_sample must still raise ValueError."""
    bm = _make_bm(num_nodes=4)
    rng_before = torch.get_rng_state()

    with pytest.raises(ValueError, match="Either s_visible or num_sample"):
        bm.gibbs_sample(num_steps=3)

    assert torch.equal(torch.get_rng_state(), rng_before)


@pytest.mark.parametrize("num_steps", [0, 3])
@pytest.mark.parametrize("n_vis", [1, 2, 4])
def test_gibbs_sample_with_only_s_visible_preserves_clamped_units(num_steps, n_vis):
    """Providing only s_visible clamps visible units and samples binary hidden states."""
    bm = _make_bm(num_nodes=4)
    s_visible = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])[:, :n_vis]

    samples = bm.gibbs_sample(num_steps=num_steps, s_visible=s_visible)

    assert samples.shape == (2, 4)
    assert samples.device == bm.device
    assert not samples.requires_grad
    torch.testing.assert_close(samples[:, :n_vis], s_visible)
    assert torch.all((samples == 0) | (samples == 1))


@pytest.mark.parametrize("num_steps", [0, 3])
@pytest.mark.parametrize("num_sample", [1, 5])
def test_gibbs_sample_with_only_num_sample_produces_binary_samples(
    num_steps, num_sample
):
    """Providing only num_sample initializes and samples the requested batch size."""
    bm = _make_bm(num_nodes=4)

    torch.manual_seed(123)
    samples_a = bm.gibbs_sample(num_steps=num_steps, num_sample=num_sample)
    torch.manual_seed(123)
    samples_b = bm.gibbs_sample(num_steps=num_steps, num_sample=num_sample)

    assert samples_a.shape == (num_sample, 4)
    assert samples_a.device == bm.device
    assert not samples_a.requires_grad
    assert torch.all((samples_a == 0) | (samples_a == 1))
    assert torch.equal(samples_a, samples_b)
