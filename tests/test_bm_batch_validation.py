"""Invalid Boltzmann-machine batches are rejected at the public entry points."""

import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine


@pytest.mark.parametrize("model_type", [BoltzmannMachine, RestrictedBoltzmannMachine])
@pytest.mark.parametrize("empty_positive", [True, False])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                 reason="CUDA unavailable")),
])
def test_objective_rejects_either_empty_batch(model_type, empty_positive, device):
    if model_type is RestrictedBoltzmannMachine:
        model = model_type(2, 2, device=device)
    else:
        model = model_type(4, device=device)
    full = torch.ones((2, 4), device=device)
    empty = full[:0]
    positive, negative = (empty, full) if empty_positive else (full, empty)

    with pytest.raises(ValueError, match="both contain at least one"):
        model.objective(positive, negative)
    assert torch.isfinite(model.objective(full, full))


def test_gibbs_rejects_ambiguous_count_before_drawing_samples():
    model = BoltzmannMachine(4, device="cpu")
    visible = torch.ones((1, 2))
    rng = torch.random.get_rng_state()

    with pytest.raises(ValueError, match="s_visible or num_sample"):
        model.gibbs_sample(num_steps=1, s_visible=visible, num_sample=5)

    torch.testing.assert_close(torch.random.get_rng_state(), rng)
    assert model.gibbs_sample(num_steps=1, s_visible=visible).shape == (1, 4)
    assert model.gibbs_sample(num_steps=1, num_sample=5).shape == (5, 4)
