"""Check both encodings against the sampler without Monte Carlo tolerances."""

from pathlib import Path
import runpy

import torch


def test_conditional_thresholds(monkeypatch):
    """Probe both sides of each exact probability with fixed uniform draws."""
    example = runpy.run_path(str(Path(__file__).parents[1] / "example/run_gibbs_conditionals.py"))
    model = example["make_model"]()
    visible = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    expected = torch.sigmoid(torch.tensor([0.3, -0.5, 1.5, 0.7]))
    for probability in example["conditional_probabilities"](model, visible):
        torch.testing.assert_close(probability, expected)

    draws = torch.cat((expected - 0.001, expected + 0.001))
    monkeypatch.setattr(torch, "rand_like", draws.to)
    clamped = visible.repeat(2, 1)
    samples = model.gibbs_sample(num_steps=1, s_visible=clamped)
    torch.testing.assert_close(samples[:, :-1], clamped)
    torch.testing.assert_close(samples[:, -1], torch.tensor([1.] * 4 + [0.] * 4))
