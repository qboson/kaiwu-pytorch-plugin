"""Regression tests for AbstractBoltzmannMachine.forward raising NotImplementedError."""

import pytest
import torch

from kaiwu.torch_plugin.bm.abstract_boltzmann_machine import AbstractBoltzmannMachine


class _IncompleteBM(AbstractBoltzmannMachine):
    def _to_ising_matrix(self):
        return None

    def _hidden_to_ising_matrix(self, s_visible):
        return None


def test_abstract_bm_forward_raises_not_implemented():
    """Calling forward() on a subclass that omits it must raise NotImplementedError."""
    bm = _IncompleteBM()
    with pytest.raises(NotImplementedError):
        bm(torch.zeros(2, 2))
