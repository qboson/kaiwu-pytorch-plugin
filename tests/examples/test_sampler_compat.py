"""Exercise sampler compatibility in the examples."""

import importlib
import importlib.util
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

import kaiwu as kw
from kaiwu.torch_plugin._kaiwu_compat import PrecisionReducer


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def cim_without_remote_access(monkeypatch, tmp_path):
    """Use the real CIM constructor without credentials or remote requests."""
    cim_module = importlib.import_module(kw.cim.CIMOptimizer.__module__)
    monkeypatch.setattr(cim_module, "ensure_license", lambda: None)
    monkeypatch.setattr(
        kw.cim.CIMOptimizer, "_get_authorization", staticmethod(lambda: "test")
    )
    monkeypatch.setattr(kw.common.CheckpointManager, "save_dir", str(tmp_path))


@pytest.mark.parametrize("use_precision_reducer", [False, True])
@pytest.mark.parametrize(
    "task_mode, modern_mode, legacy_mode",
    [
        ("optimization", "optimization", "quota"),
        ("quota", "optimization", "quota"),
        ("SAMPLING", "sampling", "sample"),
        ("sample", "sampling", "sample"),
    ],
)
@pytest.mark.usefixtures("cim_without_remote_access")
def test_dplm_cim_sampler(use_precision_reducer, task_mode, modern_mode, legacy_mode):
    """The DPLM example constructs raw and precision-reduced CIM samplers."""
    path = PROJECT_ROOT / "example/qdiffusion/dplm/models/sampler.py"
    spec = importlib.util.spec_from_file_location("dplm_sampler", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sampler = module.build_bm_sampler(
        sampler_type="cim",
        sampler_kwargs={
            "task_mode": task_mode,
            "sample_number": 10,
            "use_precision_reducer": use_precision_reducer,
        },
    )
    expected_type = (
        PrecisionReducer if use_precision_reducer else kw.cim.CIMOptimizer
    )
    assert isinstance(sampler, expected_type)
    if use_precision_reducer:
        sampler = sampler._component  # pylint: disable=protected-access
    expected_mode = modern_mode if hasattr(kw.cim, "TaskMode") else legacy_mode
    assert sampler.task_mode == expected_mode


@pytest.mark.parametrize(
    "example_path",
    ["example/run_rbm.py", "example/qdeq/simple/etth1_common.py"],
)
def test_sampler_example_imports(example_path):
    """Sampler examples import without relying on an obsolete SDK namespace."""
    runpy.run_path(str(PROJECT_ROOT / example_path))


@pytest.mark.parametrize(
    "task_mode, modern_mode, legacy_mode",
    [
        ("sampling", "sampling", "sample"),
        ("quota", "optimization", "quota"),
        (None, "optimization", "quota"),
    ],
)
@pytest.mark.usefixtures("cim_without_remote_access")
def test_cell_cim_sampler(monkeypatch, tmp_path, task_mode, modern_mode, legacy_mode):
    """The cell example accepts either SDK generation's configuration names."""
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "example/qvae_cell"))
    spec = importlib.util.spec_from_file_location(
        "cell_compat_trainer", PROJECT_ROOT / "example/qvae_cell/trainer.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = SimpleNamespace(
        sampler_type="cim", tmp_dir=str(tmp_path), task_name="cell_compat",
        project_no=None, task_mode=task_mode, sample_number=10,
        precision=8, truncated_precision=8, target_bits=100,
    )
    sampler = module.Trainer(args, "cpu").create_sampler()
    assert isinstance(sampler, PrecisionReducer)
    expected_mode = modern_mode if hasattr(kw.cim, "TaskMode") else legacy_mode
    assert sampler._component.task_mode == expected_mode  # pylint: disable=protected-access
