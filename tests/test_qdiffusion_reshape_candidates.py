"""Regression tests for QDiffusion candidate reshaping and batch-axis alignment."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class RowDistinctProposal(nn.Module):
    """Emits distinct strongly peaked logits per batch row."""

    def __init__(self, vocab_size: int = 12) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = tokens.shape
        logits = torch.full((batch_size, seq_len, self.vocab_size), -100.0)
        for row in range(batch_size):
            logits[row, :, 5 + row] = 100.0
        return logits


class RecordingEnergy(EnergyModel):
    """Records candidate inputs and returns zero energies on CPU."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        del attention_mask
        self.calls.append((noisy_tokens.detach().clone(), candidate_tokens.detach().clone()))
        return torch.zeros((candidate_tokens.size(0), 1), dtype=torch.float32)


def make_generator(**config_kwargs) -> tuple[QDiffusion, RecordingEnergy]:
    """Builds a minimal CPU QDiffusion instance for candidate-reshaping tests."""
    energy = RecordingEnergy()
    generator = QDiffusion(
        RowDistinctProposal(),
        energy,
        SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2, x_id=4),
        QDiffusionConfig(
            proposal_temperature=0.0,
            proposal_noise_scale=0.0,
            disable_resample=True,
            **config_kwargs,
        ),
    )
    return generator, energy


@pytest.mark.parametrize("size", [2, 3])
def test_reshape_candidates_preserves_batch_axis_when_square(size):
    """Square [B, k, L] tensors must not be transposed when B == k."""
    generator, _ = make_generator(num_candidates=size)
    seq_len = 4
    batch_first = torch.arange(size * size * seq_len).reshape(size, size, seq_len)

    reshaped = generator._reshape_candidates(batch_first, batch_size=size, num_candidates=size)
    idempotent = generator._reshape_candidates(reshaped, batch_size=size, num_candidates=size)

    assert reshaped.shape == (size, size, seq_len)
    assert reshaped.is_contiguous()
    torch.testing.assert_close(reshaped, batch_first)
    torch.testing.assert_close(idempotent, batch_first)


@pytest.mark.parametrize("size", [2, 3])
def test_reshape_candidates_transposes_square_when_candidates_first(size):
    """Explicit candidates_first=True transposes square [k, B, L] -> [B, k, L]."""
    generator, _ = make_generator(num_candidates=size)
    seq_len = 4
    batch_first = torch.arange(size * size * seq_len).reshape(size, size, seq_len)
    cand_first = batch_first.permute(1, 0, 2).contiguous()

    reshaped = generator._reshape_candidates(
        cand_first, batch_size=size, num_candidates=size, candidates_first=True
    )

    assert reshaped.shape == (size, size, seq_len)
    assert reshaped.is_contiguous()
    torch.testing.assert_close(reshaped, batch_first)


@pytest.mark.parametrize("batch_size,num_candidates", [(2, 3), (3, 2), (1, 3), (3, 1)])
def test_reshape_candidates_handles_non_square_3d_layouts(batch_size, num_candidates):
    """Both [B, k, L] and [k, B, L] normalize to [B, k, L] when B != k."""
    generator, _ = make_generator(num_candidates=num_candidates)
    seq_len = 5
    batch_first = torch.arange(batch_size * num_candidates * seq_len).reshape(
        batch_size, num_candidates, seq_len
    )
    cand_first = batch_first.permute(1, 0, 2).contiguous()

    out_from_batch_first = generator._reshape_candidates(batch_first, batch_size, num_candidates)
    out_from_cand_first = generator._reshape_candidates(cand_first, batch_size, num_candidates)
    out_from_explicit = generator._reshape_candidates(
        cand_first, batch_size, num_candidates, candidates_first=True
    )

    torch.testing.assert_close(out_from_batch_first, batch_first)
    torch.testing.assert_close(out_from_cand_first, batch_first)
    torch.testing.assert_close(out_from_explicit, batch_first)

    with pytest.raises(ValueError, match="Unexpected candidate tensor shape"):
        generator._reshape_candidates(
            batch_first, batch_size, num_candidates, candidates_first=True
        )


def test_reshape_candidates_handles_singleton_and_2d_edge_shapes():
    """Singleton (B=1, k=1) and 2D flattened shapes including seq_len=1 normalize to 3D."""
    generator, _ = make_generator(num_candidates=1)

    single = torch.tensor([[[5, 6, 7]]])
    torch.testing.assert_close(generator._reshape_candidates(single, 1, 1), single)
    torch.testing.assert_close(
        generator._reshape_candidates(single, 1, 1, candidates_first=True), single
    )

    # 2D [B*k, L] with L=1 must not collide with 3D [k, B, L] or [B, k, L].
    flat_1x3 = torch.tensor([[10], [11], [12]])
    out_1x3 = generator._reshape_candidates(flat_1x3, batch_size=1, num_candidates=3)
    assert out_1x3.shape == (1, 3, 1)
    torch.testing.assert_close(out_1x3, flat_1x3.reshape(1, 3, 1))

    out_3x1 = generator._reshape_candidates(flat_1x3, batch_size=3, num_candidates=1)
    assert out_3x1.shape == (3, 1, 1)
    torch.testing.assert_close(out_3x1, flat_1x3.reshape(3, 1, 1))

    # Non-contiguous 2D input in both batch-major and candidate-major order.
    base = torch.arange(24).reshape(6, 4)[:, ::2]
    assert not base.is_contiguous()
    out_batch_major = generator._reshape_candidates(base, batch_size=2, num_candidates=3)
    torch.testing.assert_close(out_batch_major, base.reshape(2, 3, 2))

    out_cand_major = generator._reshape_candidates(
        base, batch_size=2, num_candidates=3, candidates_first=True
    )
    torch.testing.assert_close(
        out_cand_major, base.reshape(3, 2, 2).permute(1, 0, 2).contiguous()
    )


@pytest.mark.parametrize(
    "shape,batch_size,num_candidates",
    [
        ((6,), 2, 3),
        ((2, 2, 3, 1), 2, 2),
        ((4, 5, 3), 2, 3),
        ((5, 3), 2, 3),
        ((6, 3), -2, -3),
    ],
)
def test_reshape_candidates_rejects_invalid_shapes(shape, batch_size, num_candidates):
    """Unrecognized ranks, mismatched sizes, or negative dims raise ValueError."""
    generator, _ = make_generator()
    tensor = torch.zeros(shape)

    with pytest.raises(ValueError, match="Unexpected candidate tensor shape"):
        generator._reshape_candidates(tensor, batch_size=batch_size, num_candidates=num_candidates)


@pytest.mark.parametrize("batch_size,num_candidates", [(2, 2), (3, 3), (2, 3), (3, 2), (1, 1)])
def test_sample_candidates_preserves_batch_alignment(batch_size, num_candidates):
    """_sample_candidates never swaps sequences across batch rows for square or non-square shapes."""
    generator, _ = make_generator(num_candidates=num_candidates)
    seq_len = 4
    logits = generator.proposal_model(torch.zeros((batch_size, seq_len), dtype=torch.long))
    masked_logits = generator._mask_logits(logits)

    tokens, scores = generator._sample_candidates(masked_logits, num_candidates=num_candidates)

    assert tokens.shape == (batch_size, num_candidates, seq_len)
    assert scores.shape == (batch_size, num_candidates, seq_len)
    for row in range(batch_size):
        assert tokens[row].eq(5 + row).all()


@pytest.mark.parametrize("batch_size,num_candidates", [(2, 2), (3, 3)])
def test_generate_end_to_end_preserves_batch_rows_when_square(batch_size, num_candidates):
    """End-to-end decoding keeps every batch item's candidates aligned with its own row."""
    generator, energy = make_generator(num_candidates=num_candidates)
    inputs = torch.tensor(
        [[1, 9, 9, 2, 0] for _ in range(batch_size)],
        dtype=torch.long,
    )

    generated = generator.generate(inputs, max_steps=1)

    expected = torch.tensor(
        [[1, 5 + row, 5 + row, 2, 0] for row in range(batch_size)],
        dtype=torch.long,
    )
    torch.testing.assert_close(generated, expected)
    _, scored_candidates = energy.calls[0]
    torch.testing.assert_close(
        scored_candidates, expected.repeat_interleave(num_candidates, dim=0)
    )
