import itertools

import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


@pytest.mark.parametrize("count", [2, 3])
def test_subset_frequencies_follow_the_conditioned_distribution(count):
    weights = torch.tensor([[0.3], [-0.8], [0.4], [-1.1]], dtype=torch.float64)
    rbm = RestrictedBoltzmannMachine(4, 1, weights, torch.tensor([1., -0.2, 0.2, 0.5, 0.]).double())
    states = torch.tensor([s for s in itertools.product((0., 1.), repeat=4) if sum(s) == count]).double()
    hidden = torch.ones(24000, 1, dtype=torch.float64)
    sample = rbm.sample_visible_with_count(hidden, count, generator=torch.Generator().manual_seed(70))
    assert torch.all(sample.sum(1) == count)
    probs = (states @ (weights[:, 0] + rbm.visible_bias)).softmax(0)
    observed = (sample[:, None] == states).all(2).double().mean(0)
    torch.testing.assert_close(observed, probs, rtol=0, atol=0.013)


def test_reproducibility_boundaries_and_invalid_counts():
    rbm = RestrictedBoltzmannMachine(4, 2, device="cpu")
    hidden = torch.eye(2)
    stream = torch.Generator().manual_seed(19)
    state = stream.get_state().clone()
    assert not rbm.sample_visible_with_count(hidden, 0, generator=stream).any()
    assert rbm.sample_visible_with_count(hidden, 4, generator=stream).all()
    assert torch.equal(state, stream.get_state())
    first = rbm.sample_visible_with_count(hidden, 1, generator=stream)
    stream.set_state(state)
    assert torch.equal(first, rbm.sample_visible_with_count(hidden, 1, generator=stream))
    with pytest.raises(ValueError, match="count"):
        rbm.sample_visible_with_count(hidden, 5)


def test_half_precision_large_finite_conditional_fields():
    weights = torch.tensor([[500.], [400.], [0.], [-1.]], dtype=torch.float16)
    rbm = RestrictedBoltzmannMachine(4, 1, weights, torch.zeros(5).half(), device="cpu")
    hidden = torch.full((8, 1), 200., dtype=torch.float16)
    visible = rbm.sample_visible_with_count(hidden, 1)
    assert visible.dtype == torch.float16
    assert torch.all(visible[:, 0] == 1)
    assert torch.all(visible.sum(dim=1) == 1)
