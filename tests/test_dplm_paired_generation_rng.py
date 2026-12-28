"""Regression tests for paired generation RNG synchronization in DPLM workflow helpers."""

import importlib
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


DPLM_ROOT = (
    Path(__file__).resolve().parents[1] / "example" / "qdiffusion" / "dplm"
)


@pytest.fixture
def dplm_workflow_modules(monkeypatch):
    """Load workflow_helpers and esm2_eval_helpers without optional omegaconf/fair-esm."""
    pkg_names = ("_dplm_test_pkg", "_dplm_test_pkg.utils", "_dplm_test_pkg.workflows")
    for name in list(sys.modules):
        if name == "_dplm_test_pkg" or name.startswith("_dplm_test_pkg."):
            monkeypatch.delitem(sys.modules, name)

    for name in pkg_names:
        module = types.ModuleType(name)
        sub_parts = name.split(".")[1:]
        module.__path__ = [str(DPLM_ROOT.joinpath(*sub_parts))]
        monkeypatch.setitem(sys.modules, name, module)

    if "esm" not in sys.modules:
        monkeypatch.setitem(sys.modules, "esm", types.ModuleType("esm"))

    workflow_helpers = importlib.import_module(
        "_dplm_test_pkg.workflows.workflow_helpers"
    )
    esm2_eval_helpers = importlib.import_module(
        "_dplm_test_pkg.workflows.esm2_eval_helpers"
    )
    return workflow_helpers, esm2_eval_helpers


class _ToyTokenizer:
    """Minimal amino-acid tokenizer matching the DPLM workflow interface."""

    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<mask>": 3,
        "X": 4,
        "A": 5,
        "C": 6,
        "D": 7,
        "E": 8,
        "F": 9,
        "G": 10,
    }
    inv = {v: k for k, v in vocab.items()}

    def __call__(
        self, text, return_tensors="pt", add_special_tokens=True, padding=False
    ):
        del return_tensors, add_special_tokens, padding
        ids = [1] + [self.vocab[ch] for ch in text] + [2]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def batch_encode_plus(
        self, texts, add_special_tokens=True, padding="longest", return_tensors="pt"
    ):
        del add_special_tokens, padding, return_tensors
        rows = []
        for text in texts:
            tokens = text.replace("<mask>", " <mask> ").split()
            ids = [1] + [self.vocab[tok] for tok in tokens] + [2]
            rows.append(ids)
        return {"input_ids": torch.tensor(rows, dtype=torch.long)}

    def batch_decode(self, tokens, skip_special_tokens=True):
        decoded = []
        for row in tokens:
            chars = [
                self.inv[int(tok)]
                for tok in row
                if not (skip_special_tokens and int(tok) in (0, 1, 2))
            ]
            decoded.append(" ".join(chars))
        return decoded


class _ToyProposal(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(11, 8)
        self.head = nn.Linear(8, 11)

    def forward(self, input_ids, **kwargs):
        del kwargs
        return self.head(torch.tanh(self.emb(input_ids)))


class _ZeroEnergy(EnergyModel):
    def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
        del noisy_tokens, attention_mask
        return torch.zeros(
            (candidate_tokens.shape[0], 1),
            dtype=torch.float32,
            device=candidate_tokens.device,
        )


class _RecordingGenerator:
    """Stub generator whose objective() consumes a configurable number of torch RNG draws."""

    def __init__(self, objective_draws: int) -> None:
        self.objective_draws = objective_draws
        self.tokenizer = _ToyTokenizer()
        self.device = torch.device("cpu")
        self.mask_id = 3
        self.objective_rng_states: list[torch.Tensor] = []
        self.generate_rng_states: list[torch.Tensor] = []

    def objective(self, batch):
        self.objective_rng_states.append(torch.get_rng_state().clone())
        if self.objective_draws > 0:
            _ = torch.rand(self.objective_draws)
        targets = batch["targets"]
        return {
            "logits": torch.zeros((*targets.shape, 11)),
            "targets": targets,
            "loss_mask": torch.ones_like(targets, dtype=torch.bool),
            "weight": torch.ones((targets.shape[0],)),
            "energy_objective": torch.tensor([0.25]),
        }

    def generate(self, target_tokens, max_steps=1, partial_masks=None):
        del max_steps, partial_masks
        self.generate_rng_states.append(torch.get_rng_state().clone())
        # Draw random amino-acid tokens [5..10] using the current RNG state.
        length = target_tokens.shape[1] - 2
        body = torch.randint(5, 11, (1, length), dtype=torch.long)
        return torch.cat(
            [
                torch.tensor([[1]], dtype=torch.long),
                body,
                torch.tensor([[2]], dtype=torch.long),
            ],
            dim=1,
        )


def test_paired_generation_enters_generate_with_identical_rng_despite_objective_draws(
    dplm_workflow_modules, tmp_path
):
    workflow_helpers, _ = dplm_workflow_modules
    records = [("seq1", "ACDEFG"), ("seq2", "GFEDCA"), ("seq3", "AAAGGG")]

    baseline_gen = _RecordingGenerator(objective_draws=1)
    guided_gen = _RecordingGenerator(objective_draws=64)

    base_recs, base_rows = workflow_helpers.run_generation_over_records(
        baseline_gen,
        records,
        max_steps=4,
        seed_base=100,
        output_dir=tmp_path / "baseline",
        label="proposal_only",
    )
    guided_recs, guided_rows = workflow_helpers.run_generation_over_records(
        guided_gen,
        records,
        max_steps=4,
        seed_base=100,
        output_dir=tmp_path / "guided",
        label="energy_guided",
    )

    assert base_recs == guided_recs
    assert len(base_rows) == len(guided_rows) == 3
    for idx in range(len(records)):
        assert torch.equal(
            baseline_gen.objective_rng_states[idx],
            guided_gen.objective_rng_states[idx],
        )
        assert torch.equal(
            baseline_gen.generate_rng_states[idx],
            guided_gen.generate_rng_states[idx],
        )
    # Different records still receive distinct seeds (seed_base + index).
    assert not torch.equal(
        baseline_gen.generate_rng_states[0], baseline_gen.generate_rng_states[1]
    )
    assert (tmp_path / "baseline" / "proposal_only_generated_sequences.fasta").exists()
    assert (tmp_path / "guided" / "energy_guided_generation_summary.tsv").exists()


def test_workflow_helpers_generate_rng_matches_esm2_eval_helpers(
    dplm_workflow_modules, tmp_path
):
    workflow_helpers, esm2_eval_helpers = dplm_workflow_modules
    records = [("seq1", "ACDEFG"), ("seq2", "GFEDCA")]

    train_workflow_gen = _RecordingGenerator(objective_draws=37)
    eval_workflow_gen = _RecordingGenerator(objective_draws=0)

    recs_train, _ = workflow_helpers.run_generation_over_records(
        train_workflow_gen,
        records,
        max_steps=3,
        seed_base=77,
        output_dir=tmp_path / "train_flow",
        label="train",
    )
    recs_eval = esm2_eval_helpers.run_generation_over_records(
        eval_workflow_gen,
        records,
        max_steps=3,
        seed_base=77,
        output_fasta_path=tmp_path / "eval_flow.fasta",
        label="eval",
    )

    assert recs_train == recs_eval
    for idx in range(len(records)):
        assert torch.equal(
            train_workflow_gen.generate_rng_states[idx],
            eval_workflow_gen.generate_rng_states[idx],
        )


def test_real_qdiffusion_paired_zero_guidance_is_invariant_to_objective_coupling(
    dplm_workflow_modules, tmp_path
):
    workflow_helpers, _ = dplm_workflow_modules
    torch.manual_seed(0)
    proposal = _ToyProposal()
    tokenizer = _ToyTokenizer()
    token_spec = SequenceTokenSpec(
        pad_id=0, bos_id=1, eos_id=2, mask_id=3, x_id=4, tokenizer=tokenizer
    )

    def build_gen(use_coupled: bool, num_candidates: int) -> QDiffusion:
        gen = QDiffusion(
            proposal_model=proposal,
            energy_model=_ZeroEnergy(),
            token_spec=token_spec,
            config=QDiffusionConfig(
                num_diffusion_timesteps=6,
                num_candidates=num_candidates,
                use_coupled_sampling=use_coupled,
                proposal_temperature=0.0,
                proposal_noise_scale=0.0,
                disable_resample=True,
            ),
        )
        gen.device = torch.device("cpu")
        return gen

    records = [("seq1", "ACDEFG"), ("seq2", "GFEDCA"), ("seq3", "AAAGGG")]
    # Even when objective() differs (coupled vs uncoupled, 1 vs 8 candidates),
    # zero-energy deterministic proposal generation must yield identical sequences.
    base_recs, _ = workflow_helpers.run_generation_over_records(
        build_gen(use_coupled=False, num_candidates=1),
        records,
        max_steps=4,
        seed_base=42,
        output_dir=tmp_path / "base",
        label="base",
    )
    guided_recs, _ = workflow_helpers.run_generation_over_records(
        build_gen(use_coupled=True, num_candidates=8),
        records,
        max_steps=4,
        seed_base=42,
        output_dir=tmp_path / "guided",
        label="guided",
    )
    assert base_recs == guided_recs


def test_run_structural_validation_isolates_objective_and_generate_when_seeded(
    dplm_workflow_modules,
):
    workflow_helpers, _ = dplm_workflow_modules
    record = ("seq1", "ACDEFG")

    gen_a = _RecordingGenerator(objective_draws=2)
    gen_b = _RecordingGenerator(objective_draws=40)

    res_a = workflow_helpers.run_structural_validation(
        gen_a, record, max_length=6, steps=2, seed=123
    )
    res_b = workflow_helpers.run_structural_validation(
        gen_b, record, max_length=6, steps=2, seed=123
    )

    assert res_a["generated_prefix"] == res_b["generated_prefix"]
    assert torch.equal(gen_a.generate_rng_states[0], gen_b.generate_rng_states[0])

    # Backward compatibility: calling without seed continues to work.
    res_unseeded = workflow_helpers.run_structural_validation(
        _RecordingGenerator(objective_draws=1), record, max_length=6, steps=2
    )
    assert res_unseeded["header"] == "seq1"
    assert res_unseeded["generated_length"] == 6
