"""Regression tests for DPLM ESM2 evaluation helper routines."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
DPLM_DIR = REPO_ROOT / "example" / "qdiffusion" / "dplm"
HELPERS_PATH = DPLM_DIR / "workflows" / "esm2_eval_helpers.py"


def _load_helpers_module():
    """Load esm2_eval_helpers directly from the example workflow path."""
    if str(DPLM_DIR) not in sys.path:
        sys.path.insert(0, str(DPLM_DIR))
    spec = importlib.util.spec_from_file_location("dplm_esm2_eval_helpers", HELPERS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _DummyAlphabet:  # pylint: disable=too-few-public-methods
    """Minimal ESM2-compatible alphabet supporting special tokens and truncation."""

    def __init__(
        self,
        *,
        prepend_bos: bool = True,
        append_eos: bool = True,
        max_residues: int | None = None,
    ) -> None:
        self.padding_idx = 0
        self.cls_idx = 1
        self.eos_idx = 2
        self.mask_idx = 3
        self.prepend_bos = prepend_bos
        self.append_eos = append_eos
        self.max_residues = max_residues
        self._vocab = {"A": 4, "C": 5, "D": 6, "E": 7, "<mask>": self.mask_idx}

    def _tokenize(self, sequence: str) -> list[int]:
        tokens: list[int] = []
        index = 0
        while index < len(sequence):
            if sequence.startswith("<mask>", index):
                tokens.append(self.mask_idx)
                index += len("<mask>")
            else:
                tokens.append(self._vocab.get(sequence[index], 8))
                index += 1
        if self.max_residues is not None:
            tokens = tokens[: self.max_residues]
        if self.prepend_bos:
            tokens = [self.cls_idx, *tokens]
        if self.append_eos:
            tokens = [*tokens, self.eos_idx]
        return tokens

    def get_batch_converter(self):
        """Return a batch converter matching fair-esm's tuple output."""

        def convert(batch: list[tuple[str, str]]):
            labels = [label for label, _ in batch]
            seqs = [seq for _, seq in batch]
            encoded = [self._tokenize(seq) for seq in seqs]
            max_len = max(len(row) for row in encoded)
            tensor = torch.full((len(encoded), max_len), self.padding_idx, dtype=torch.long)
            for row_idx, row in enumerate(encoded):
                tensor[row_idx, : len(row)] = torch.tensor(row, dtype=torch.long)
            return labels, seqs, tensor

        return convert


class _DummyEsmModel(nn.Module):
    """Deterministic ESM2 stub that assigns distinct vectors to EOS and PAD."""

    def __init__(self) -> None:
        super().__init__()
        self.num_layers = 1
        self.calls = 0

    def forward(self, tokens: torch.Tensor, *, repr_layers: list[int], return_contacts: bool):
        """Return token-ID-keyed 2D embeddings where PAD and EOS are large outliers."""
        del return_contacts
        self.calls += 1
        table = torch.tensor(
            [
                [1000.0, 1000.0],  # 0: PAD (outlier)
                [-500.0, -500.0],  # 1: BOS (outlier)
                [500.0, 500.0],  # 2: EOS (outlier)
                [3.0, 30.0],  # 3: <mask>
                [1.0, 10.0],  # 4: A
                [2.0, 20.0],  # 5: C
                [4.0, 40.0],  # 6: D
                [5.0, 50.0],  # 7: E
                [6.0, 60.0],  # 8: other
            ],
            dtype=torch.float32,
            device=tokens.device,
        )
        return {"representations": {repr_layers[0]: table[tokens]}}


def test_mean_pooling_excludes_eos_and_pad_for_multichar_special_tokens():
    """Multi-character tokens like <mask> must not pull EOS/PAD into mean pooling."""
    helpers = _load_helpers_module()
    alphabet = _DummyAlphabet()
    model = _DummyEsmModel()

    records = [("masked", "A<mask>E"), ("longer", "ACDEACDE")]
    embeddings = helpers.embed_sequences(
        records,
        model=model,
        alphabet=alphabet,
        device=torch.device("cpu"),
        batch_size=2,
        pooling="mean",
    )

    torch.testing.assert_close(embeddings["masked"], torch.tensor([3.0, 30.0]))


def test_mean_pooling_respects_truncated_token_length():
    """Truncated sequences must pool only the retained residue tokens, excluding EOS."""
    helpers = _load_helpers_module()
    alphabet = _DummyAlphabet(max_residues=2)
    model = _DummyEsmModel()

    embeddings = helpers.embed_sequences(
        [("long_seq", "ACDEACDE")],
        model=model,
        alphabet=alphabet,
        device=torch.device("cpu"),
        batch_size=1,
        pooling="mean",
    )

    torch.testing.assert_close(embeddings["long_seq"], torch.tensor([1.5, 15.0]))


def test_mean_pooling_respects_alphabet_bos_and_eos_flags():
    """Alphabets without BOS/EOS markers must still pool every residue token."""
    helpers = _load_helpers_module()
    alphabet = _DummyAlphabet(prepend_bos=False, append_eos=False)
    model = _DummyEsmModel()

    embeddings = helpers.embed_sequences(
        [("plain", "AE")],
        model=model,
        alphabet=alphabet,
        device=torch.device("cpu"),
        batch_size=1,
        pooling="mean",
    )

    torch.testing.assert_close(embeddings["plain"], torch.tensor([3.0, 30.0]))


@pytest.mark.parametrize("bad_batch_size", [0, -1, -4])
def test_chunked_and_embed_sequences_reject_non_positive_batch_size(bad_batch_size):
    """Non-positive batch_size must raise ValueError instead of silently yielding nothing."""
    helpers = _load_helpers_module()
    alphabet = _DummyAlphabet()
    model = _DummyEsmModel()

    with pytest.raises(ValueError, match="batch_size"):
        list(helpers.chunked([("a", "AC")], bad_batch_size))

    with pytest.raises(ValueError, match="batch_size"):
        helpers.embed_sequences(
            [("a", "AC")],
            model=model,
            alphabet=alphabet,
            device=torch.device("cpu"),
            batch_size=bad_batch_size,
            pooling="mean",
        )
    assert model.calls == 0


def test_embed_sequences_validates_pooling_before_running_model():
    """Unsupported pooling modes should fail fast before running model inference."""
    helpers = _load_helpers_module()
    alphabet = _DummyAlphabet()
    model = _DummyEsmModel()

    with pytest.raises(ValueError, match="Unsupported pooling mode"):
        helpers.embed_sequences(
            [("a", "AC")],
            model=model,
            alphabet=alphabet,
            device=torch.device("cpu"),
            batch_size=1,
            pooling="invalid_mode",
        )
    assert model.calls == 0


def test_evaluate_candidate_set_with_stub_embeddings():
    """End-to-end helper evaluation works cleanly without fair-esm installed."""
    helpers = _load_helpers_module()
    alphabet = _DummyAlphabet()
    model = _DummyEsmModel()
    ref_records = [("p1", "AC"), ("p2", "DE")]
    cand_records = [("p1", "AC"), ("p2", "AE")]

    ref_emb = helpers.embed_sequences(
        ref_records,
        model=model,
        alphabet=alphabet,
        device=torch.device("cpu"),
        batch_size=2,
        pooling="mean",
    )
    cand_emb = helpers.embed_sequences(
        cand_records,
        model=model,
        alphabet=alphabet,
        device=torch.device("cpu"),
        batch_size=2,
        pooling="mean",
    )
    rows, summary = helpers.evaluate_candidate_set(
        label="guided",
        reference_records=ref_records,
        candidate_records=cand_records,
        reference_embeddings=ref_emb,
        candidate_embeddings=cand_emb,
        pair_mode="header",
    )

    assert len(rows) == 2
    assert summary.paired_count == 2
    assert rows[0].l2_distance == pytest.approx(0.0, abs=1e-6)
    assert rows[1].l2_distance > 0.0
