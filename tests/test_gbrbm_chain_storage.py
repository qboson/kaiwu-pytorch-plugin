"""A long Gibbs chain needs only bounded intermediate state storage."""

import weakref

import pytest
import torch

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


@pytest.mark.parametrize("gaussian_start", [True, False])
def test_retained_states_are_copied_in_step_order(monkeypatch, gaussian_start):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(71)
        model = GaussianBernoulliRestrictedBoltzmannMachine(2, 3, device=torch.device("cpu"))
        start = torch.zeros(4, 2 if gaussian_start else 3)
        kwargs = {"s_gaussian" if gaussian_start else "s_bernoulli": start}
        state = torch.get_rng_state()
        batch = start
        expected = []
        for _ in range(12):
            if gaussian_start:
                hidden = model.infer_from_gaussian(batch)[:, 2:]
                full = model.infer_from_bernoulli(hidden)
                batch = full[:, :2]
            else:
                visible = model.infer_from_bernoulli(batch)[:, :2]
                full = model.infer_from_gaussian(visible)
                batch = full[:, 2:]
            expected.append(full)
        end = torch.get_rng_state()

        name = "infer_from_bernoulli" if gaussian_start else "infer_from_gaussian"
        transition = getattr(model, name)
        outputs = []
        live_counts = []

        def observe(x):
            result = transition(x)
            outputs.append(weakref.ref(result))
            live_counts.append(sum(ref() is not None for ref in outputs))
            return result

        monkeypatch.setattr(model, name, observe)
        torch.set_rng_state(state)
        actual = model.gibbs_sample(12, **kwargs)
        torch.testing.assert_close(actual, torch.cat(expected), rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), end)
        assert len(outputs) == 12
        assert max(live_counts) <= 2
