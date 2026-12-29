"""Regression tests for FP16 Hamiltonian accumulation overflow in BM and RBM."""

import torch

from kaiwu.torch_plugin.bm.full_boltzmann_machine import BoltzmannMachine
from kaiwu.torch_plugin.bm.restricted_boltzmann_machine import (
    RestrictedBoltzmannMachine,
)


def test_bm_fp16_hamiltonian_does_not_overflow():
    """Large FP16 BoltzmannMachine Hamiltonian must stay finite."""
    bm = BoltzmannMachine(num_nodes=256).half()
    with torch.no_grad():
        bm.linear_bias.fill_(1.0)
        bm.quadratic_coef.fill_(2.0)
    s = torch.ones((2, 256), dtype=torch.float16)

    energy = bm(s)
    assert torch.isfinite(energy).all()


def test_rbm_fp16_hamiltonian_does_not_overflow():
    """Large FP16 RBM Hamiltonian with zero hidden units must not produce NaN/inf."""
    rbm = RestrictedBoltzmannMachine(num_visible=256, num_hidden=256).half()
    with torch.no_grad():
        rbm.linear_bias.fill_(1.0)
        rbm.quadratic_coef.fill_(300.0)
    s = torch.ones((2, 512), dtype=torch.float16)
    s[:, 256:] = 0.0

    energy = rbm(s)
    assert torch.isfinite(energy).all()
