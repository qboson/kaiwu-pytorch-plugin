"""Regression tests for autograd version tracking in BM/RBM clip_parameters."""

import torch

from kaiwu.torch_plugin.bm.full_boltzmann_machine import BoltzmannMachine
from kaiwu.torch_plugin.bm.restricted_boltzmann_machine import (
    RestrictedBoltzmannMachine,
)


def test_bm_clip_parameters_increments_version_counter():
    """BoltzmannMachine.clip_parameters must increment tensor _version."""
    bm = BoltzmannMachine(num_nodes=4)
    v_lin = bm.linear_bias._version
    v_quad = bm.quadratic_coef._version

    bm.clip_parameters((-0.5, 0.5), (-0.5, 0.5))

    assert bm.linear_bias._version > v_lin
    assert bm.quadratic_coef._version > v_quad
    assert (bm.linear_bias.abs() <= 0.5).all()
    assert (bm.quadratic_coef.abs() <= 0.5).all()


def test_rbm_clip_parameters_increments_version_counter():
    """RestrictedBoltzmannMachine.clip_parameters must increment tensor _version."""
    rbm = RestrictedBoltzmannMachine(num_visible=2, num_hidden=2)
    v_lin = rbm.linear_bias._version
    v_quad = rbm.quadratic_coef._version

    rbm.clip_parameters((-0.5, 0.5), (-0.5, 0.5))

    assert rbm.linear_bias._version > v_lin
    assert rbm.quadratic_coef._version > v_quad
    assert (rbm.linear_bias.abs() <= 0.5).all()
    assert (rbm.quadratic_coef.abs() <= 0.5).all()
