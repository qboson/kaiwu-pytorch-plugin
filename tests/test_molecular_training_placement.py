"""Model-owned tensor placement in both molecular training pipelines."""

from contextlib import contextmanager
import importlib
import itertools
from pathlib import Path
import sys
from types import SimpleNamespace
import warnings

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


@contextmanager
def _load_modules(arm):
    """Load one mirrored example tree without leaking its package or warnings."""
    prefix = "qc_mol_design"
    saved_modules = {
        name: value for name, value in sys.modules.items()
        if name == prefix or name.startswith(prefix + ".")
    }
    saved_path = sys.path[:]
    saved_filters = warnings.filters[:]
    for name in saved_modules:
        del sys.modules[name]
    directory = Path(__file__).resolve().parents[1] / "example/molecular_design" / arm
    sys.path.insert(0, str(directory))
    try:
        modules = SimpleNamespace(**{
            name: importlib.import_module(prefix + "." + path)
            for name, path in {
                "config": "config", "graph": "models.graph_conv",
                "crbm": "models.crbm", "predictor": "models.predictors",
                "cd": "training.cd_trainer", "qc": "training.qc_trainer",
            }.items()
        })
        config = modules.config.CFG
        config.gcn_layers = 1
        config.gcn_hidden = 4
        config.fp_dim = 4
        config.n_hidden = 2
        config.epochs = 1
        config.patience = 2
        config.qc_sa_reads = 2
        config.qc_sa_sweeps = 5
        yield modules
    finally:
        for name in list(sys.modules):
            if name == prefix or name.startswith(prefix + "."):
                del sys.modules[name]
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path
        warnings.filters[:] = saved_filters


@pytest.fixture(name="molecular", params=("cim_sa", "sqa"))
def molecular_modules(request):
    """Provide a small real model configuration for each example tree."""
    with _load_modules(request.param) as modules:
        yield modules


def _batch(config):
    """Build valid three-atom graphs, one-hot labels, and property targets."""
    atoms = torch.zeros(4, 3, 9)
    atoms[:, 0, 0] = 1
    atoms[:, 1, 0] = 1
    atoms[:, 2, 2] = 1
    adjacency = torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
    adjacency = adjacency.expand(4, -1, -1).clone()
    degrees = adjacency.sum(-1).long()
    labels = torch.zeros(4, config.n_vis)
    for offset in config.prop_offsets:
        labels[:, offset + 1] = 1
    properties = torch.tensor([
        [.6, 1., 3.], [.7, 1.5, 2.5], [.5, .8, 3.2], [.8, 2., 2.],
    ])
    return atoms, adjacency, degrees, labels, properties


def _fixed_negative_phase(model, fingerprints, n_reads, *_args, **_kwargs):
    """Isolate QC tensor handoffs with fixed valid states and read multiplicity."""
    indices = torch.arange(len(fingerprints)).repeat_interleave(n_reads)
    labels = fingerprints.new_zeros((len(indices), model.rbm.num_visible))
    for offset in range(0, model.rbm.num_visible, 10):
        labels[:, offset] = 1
    hidden = fingerprints.new_zeros((len(indices), model.rbm.num_hidden))
    return labels, hidden, indices


@pytest.mark.parametrize("trainer_name", ("cd", "qc"))
@pytest.mark.parametrize("dtypes", list(itertools.product(
    (torch.float32, torch.float64), repeat=3,
)))
def test_complete_training_with_independent_model_dtypes(
    molecular, monkeypatch, trainer_name, dtypes,
):
    """Both model-training stages must complete and update their own parameters."""
    torch.manual_seed(23)
    gcn = molecular.graph.NeuralFingerprint().to(dtype=dtypes[0])
    crbm = molecular.crbm.CRBM().to(dtype=dtypes[1])
    predictor = molecular.predictor.MultiPropertyPredictor().to(dtype=dtypes[2])
    monkeypatch.setattr(molecular.qc, "_sample_neg_phase_sa", _fixed_negative_phase)
    trainer_class = molecular.cd.CDTrainer if trainer_name == "cd" else molecular.qc.QCTrainer
    trainer = trainer_class(gcn, crbm, predictor)
    batch = _batch(molecular.config.CFG)
    originals = [tensor.clone() for tensor in batch]
    loader = DataLoader(TensorDataset(*batch), batch_size=2)
    before_crbm = [parameter.detach().clone() for parameter in crbm.parameters()]
    before_predictor = [parameter.detach().clone() for parameter in predictor.parameters()]
    before_gcn = [parameter.detach().clone() for parameter in gcn.parameters()]

    history = trainer.train(loader, loader, tag="placement-regression")

    assert len(history) == len(trainer.predictor_history) == 1
    for record in history + trainer.predictor_history:
        assert all(torch.isfinite(torch.tensor(value)) for value in record.values())
    assert any(
        not torch.equal(old, parameter)
        for old, parameter in zip(before_crbm, crbm.parameters())
    )
    assert any(
        not torch.equal(old, parameter)
        for old, parameter in zip(before_predictor, predictor.parameters())
    )
    for old, parameter in zip(before_gcn, gcn.parameters()):
        torch.testing.assert_close(old, parameter, rtol=0, atol=0)
        assert not parameter.requires_grad
    for model, dtype in zip((gcn, crbm, predictor), dtypes):
        assert all(parameter.dtype == dtype for parameter in model.parameters())
        assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    for original, tensor in zip(originals, batch):
        torch.testing.assert_close(original, tensor, rtol=0, atol=0)
        assert original.dtype == tensor.dtype


@pytest.mark.parametrize("dtypes", list(itertools.product(
    (torch.float32, torch.float64), repeat=2,
)))
def test_predictor_preserves_original_mse_and_bias_gradients(molecular, dtypes):
    """A zero predictor has an independent closed-form loss and bias gradient."""
    torch.manual_seed(7)
    # Keep the analytic gradients below the configured clipping threshold.
    molecular.config.CFG.grad_clip = 100.0
    crbm = molecular.crbm.CRBM().to(dtype=dtypes[0])
    predictor = molecular.predictor.MultiPropertyPredictor().to(dtype=dtypes[1])
    with torch.no_grad():
        for parameter in predictor.parameters():
            parameter.zero_()
    optimizer = torch.optim.SGD(predictor.parameters(), lr=0)
    fingerprints = torch.full((4, 4), .25)
    labels, properties = _batch(molecular.config.CFG)[-2:]
    batch = (fingerprints, labels, properties)
    originals = [tensor.clone() for tensor in batch]

    history = molecular.cd._train_property_predictor(  # pylint: disable=protected-access
        crbm, predictor, optimizer, [batch], [batch], "mse-reference",
    )

    expected = properties.double().square().mean(0).sum().item()
    assert history[0]["pred_loss"] == pytest.approx(expected, rel=2e-6)
    assert history[0]["val_pred_loss"] == pytest.approx(expected, rel=2e-6)
    for index, name in enumerate(predictor.PROPS):
        bias = predictor.heads[name].net.bias
        expected_gradient = (-2 * properties[:, index].double().mean()).reshape(1).to(bias)
        torch.testing.assert_close(bias.grad, expected_gradient, rtol=2e-6, atol=1e-7)
    assert all(parameter.grad is None for parameter in crbm.parameters())
    for original, tensor in zip(originals, batch):
        torch.testing.assert_close(original, tensor, rtol=0, atol=0)
        assert original.dtype == tensor.dtype


def test_fingerprint_precomputation_retains_degree_and_cache_ownership(molecular):
    """Floating graph inputs follow the encoder while integer labels stay intact."""
    gcn = molecular.graph.NeuralFingerprint().double()
    crbm = molecular.crbm.CRBM()
    predictor = molecular.predictor.MultiPropertyPredictor()
    trainer = molecular.cd.CDTrainer(gcn, crbm, predictor)
    batch = _batch(molecular.config.CFG)
    seen = []
    handle = gcn.register_forward_pre_hook(
        lambda _module, inputs: seen.append(tuple(tensor.dtype for tensor in inputs))
    )
    try:
        cached = trainer.precompute_batches([batch])
    finally:
        handle.remove()
    assert seen == [(torch.float64, torch.float64, torch.int64)]
    assert cached[0][0].dtype == torch.float64
    assert cached[0][1] is batch[3] and cached[0][2] is batch[4]
    assert all(tensor.dtype == torch.float32 for tensor in (batch[0], batch[1], batch[3], batch[4]))
