"""Regression tests for QDiffusion energy_temperature=0 greedy reranking and validation."""

import unittest

import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _DummyProposal(nn.Module):
    """Minimal proposal stub returning deterministic logits."""

    def forward(self, noisy_tokens):
        return torch.zeros((*noisy_tokens.shape, 10), dtype=torch.float32)


class _FixedEnergyModel(EnergyModel):
    """Returns caller-supplied energies with a chosen dtype."""

    def __init__(self, energies: torch.Tensor):
        super().__init__()
        self._energies = energies

    def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
        del noisy_tokens, candidate_tokens, attention_mask
        return self._energies.reshape(-1, 1)


class TestQDiffusionEnergySelection(unittest.TestCase):
    """Ensure candidate reranking supports greedy selection, low precision, and validation."""

    def setUp(self):
        self.spec = SequenceTokenSpec(mask_id=0, pad_id=1, bos_id=2, eos_id=3)
        self.noisy = torch.tensor([[2, 0, 0, 3], [2, 0, 0, 3]])
        self.cands = torch.tensor(
            [
                [[2, 4, 4, 3], [2, 5, 5, 3], [2, 6, 6, 3]],
                [[2, 7, 7, 3], [2, 8, 8, 3], [2, 9, 9, 3]],
            ]
        )
        self.scores = torch.arange(24, dtype=torch.float32).view(2, 3, 4)

    def test_energy_temperature_zero_selects_lowest_energy_deterministically(self):
        """energy_temperature=0 picks the argmin energy without dividing by zero."""
        energies = torch.tensor([[3.0, -2.5, 1.0], [0.5, 4.0, -1.0]])
        qd = QDiffusion(
            _DummyProposal(),
            _FixedEnergyModel(energies),
            self.spec,
            QDiffusionConfig(num_candidates=3, energy_temperature=0.0),
        )
        tokens, scores = qd._select_candidates(self.noisy, self.cands, self.scores)
        torch.testing.assert_close(tokens[0], self.cands[0, 1])
        torch.testing.assert_close(tokens[1], self.cands[1, 2])
        torch.testing.assert_close(scores[0], self.scores[0, 1])
        torch.testing.assert_close(scores[1], self.scores[1, 2])

    def test_rejects_negative_and_non_finite_energy_temperature(self):
        """Negative, NaN, and infinite energy temperatures raise ValueError."""
        for bad in (-1.0, float("nan"), float("inf")):
            with self.subTest(energy_temperature=bad):
                with self.assertRaises(ValueError):
                    QDiffusion(
                        _DummyProposal(),
                        _FixedEnergyModel(torch.zeros(2, 3)),
                        self.spec,
                        QDiffusionConfig(num_candidates=3, energy_temperature=bad),
                    )

    def test_low_precision_energies_rerank_stably(self):
        """FP16 and BF16 energies upcast before softmax/multinomial sampling."""
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                energies = torch.tensor([[100.0, -100.0, 50.0], [0.0, 20.0, -50.0]], dtype=dtype)
                qd = QDiffusion(
                    _DummyProposal(),
                    _FixedEnergyModel(energies),
                    self.spec,
                    QDiffusionConfig(num_candidates=3, energy_temperature=0.5),
                )
                tokens, _ = qd._select_candidates(self.noisy, self.cands, self.scores)
                torch.testing.assert_close(tokens[0], self.cands[0, 1])
                torch.testing.assert_close(tokens[1], self.cands[1, 2])


if __name__ == "__main__":
    unittest.main()
