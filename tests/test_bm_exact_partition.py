"""Compare chunked full-BM normalization against a literal state enumeration."""

from itertools import product

import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine


@pytest.mark.parametrize("chunk_size", [1, 3, 20])
def test_log_partition_matches_the_model_hamiltonian(chunk_size):
    bias = torch.tensor([300., -222., 4.], dtype=torch.float64)
    coupling = torch.tensor([[20., -25., 12.], [60., 4., -.7], [10., 9., 3.]], dtype=torch.float64)
    model = BoltzmannMachine(3, quadratic_coef=coupling, linear_bias=bias, device="cpu")
    states = torch.tensor(list(product((0., 1.), repeat=3)), dtype=torch.float64)

    result = model.exact_log_partition(chunk_size=chunk_size)

    torch.testing.assert_close(result, torch.logsumexp(-model(states), dim=0))
    assert not result.requires_grad


def test_log_partition_checks_the_enumeration_budget_first():
    model = BoltzmannMachine(5, device="cpu")
    with pytest.raises(ValueError, match="node limit"):
        model.exact_log_partition(max_nodes=4)
    with pytest.raises(ValueError, match="chunk_size"):
        model.exact_log_partition(chunk_size=0)
