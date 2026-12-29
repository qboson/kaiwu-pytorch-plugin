"""Regression tests for coupled sampling mask nesting in QDiffusion."""

import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _DummyModule(nn.Module):
    def forward(self, x, **kwargs):
        del kwargs
        return x


def _build_model(num_timesteps: int = 4) -> QDiffusion:
    spec = SequenceTokenSpec(mask_id=0, pad_id=99, bos_id=98, eos_id=97)
    cfg = QDiffusionConfig(
        use_coupled_sampling=True,
        num_diffusion_timesteps=num_timesteps,
    )
    return QDiffusion(_DummyModule(), _DummyModule(), spec, cfg, freeze_proposal=False)


def test_sample_coupled_same_timestep_matches_first_mask():
    """When t1 == t2, both coupled views must share the exact same mask and tokens."""
    model = _build_model(num_timesteps=4)
    clean = torch.arange(1, 17).reshape(4, 4)
    maskable = torch.tensor(
        [
            [True, True, True, False],
            [True, False, True, True],
            [True, True, True, True],
            [False, True, True, True],
        ]
    )

    for seed in range(50):
        torch.manual_seed(seed)
        t = torch.tensor([1, 2, 3, 4])
        out = model._sample_coupled(clean, t, t.clone(), maskable)
        first_mask, second_mask = out["loss_mask"].chunk(2)
        first_x, second_x = out["x_t"].chunk(2)

        assert torch.equal(first_mask, second_mask)
        assert torch.equal(first_x, second_x)


def test_sample_coupled_preserves_nesting_for_ordered_and_equal_timesteps():
    """For all coupled pairs, the smaller-timestep mask must be a subset of the larger."""
    model = _build_model(num_timesteps=6)
    clean = torch.arange(1, 33).reshape(8, 4)
    maskable = torch.ones_like(clean, dtype=torch.bool)

    for seed in range(50):
        torch.manual_seed(seed)
        t1 = torch.randint(1, 7, (8,))
        t2 = torch.randint(1, 7, (8,))
        out = model._sample_coupled(clean, t1, t2, maskable)
        first_mask, second_mask = out["loss_mask"].chunk(2)

        assert not (second_mask & ~first_mask).any()
