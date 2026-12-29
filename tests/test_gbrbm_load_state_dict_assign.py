"""Regression tests for GBRBM metadata sync after load_state_dict(assign=True)."""

import torch
from torch import nn

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


def test_gbrbm_load_state_dict_assign_syncs_dtype_and_gibbs_sample():
    """assign=True loading float64 weights into float32 GBRBM must update dtype."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        2, 2, device="cpu", dtype=torch.float32
    )
    state_dict = GaussianBernoulliRestrictedBoltzmannMachine(
        2, 2, device="cpu", dtype=torch.float64
    ).state_dict()

    model.load_state_dict(state_dict, assign=True)

    assert model.dtype == torch.float64
    assert next(model.parameters()).dtype == torch.float64

    samples = model.gibbs_sample(n_step=1, n_sample=2)
    assert samples.dtype == torch.float64

    ising = model._to_ising_matrix()
    assert str(ising.dtype) == "float64"


def test_gbrbm_nested_load_state_dict_assign_syncs_dtype():
    """assign=True on a parent nn.Module must also synchronize child GBRBM metadata."""
    parent = nn.Module()
    parent.gbrbm = GaussianBernoulliRestrictedBoltzmannMachine(
        2, 2, device="cpu", dtype=torch.float32
    )
    src = nn.Module()
    src.gbrbm = GaussianBernoulliRestrictedBoltzmannMachine(
        2, 2, device="cpu", dtype=torch.float64
    )

    parent.load_state_dict(src.state_dict(), assign=True)

    assert parent.gbrbm.dtype == torch.float64
    samples = parent.gbrbm.gibbs_sample(n_step=1, n_sample=2)
    assert samples.dtype == torch.float64
