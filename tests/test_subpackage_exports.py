"""Contract tests for grouped subpackage public exports."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

import kaiwu.torch_plugin as root_pkg
from kaiwu.torch_plugin import bm, optimization, quantum_ai


@pytest.mark.parametrize(
    "subpackage, expected_names",
    [
        (
            bm,
            [
                "AbstractBoltzmannMachine",
                "BoltzmannMachine",
                "EPConv2d",
                "EPLinear",
                "EquilibriumPropagation",
                "GaussianBernoulliRestrictedBoltzmannMachine",
                "RestrictedBoltzmannMachine",
                "UnsupervisedDBN",
            ],
        ),
        (
            optimization,
            [
                "FeatureSelectionWrapper",
                "QuadraticLinearSolver",
            ],
        ),
        (
            quantum_ai,
            [
                "AutoEncoderBase",
                "EnergyModel",
                "QDEQ",
                "QDEQConfig",
                "QDiffusion",
                "QDiffusionConfig",
                "QVAE",
            ],
        ),
    ],
)
def test_subpackage_exports_and_all_match(subpackage, expected_names) -> None:
    """Each grouped subpackage defines __all__ and exposes matching symbols."""
    assert hasattr(subpackage, "__all__")
    assert sorted(subpackage.__all__) == sorted(expected_names)
    for name in expected_names:
        symbol = getattr(subpackage, name)
        assert symbol.__name__ == name
        if hasattr(root_pkg, name):
            assert symbol is getattr(root_pkg, name)


@pytest.mark.parametrize(
    "import_stmt",
    [
        "from kaiwu.torch_plugin.bm import BoltzmannMachine, RestrictedBoltzmannMachine, GaussianBernoulliRestrictedBoltzmannMachine, UnsupervisedDBN, EquilibriumPropagation, EPLinear, EPConv2d, AbstractBoltzmannMachine",
        "from kaiwu.torch_plugin.quantum_ai import QVAE, AutoEncoderBase, QDEQ, QDEQConfig, QDiffusion, QDiffusionConfig, EnergyModel",
        "from kaiwu.torch_plugin.optimization import FeatureSelectionWrapper, QuadraticLinearSolver",
    ],
)
def test_subpackage_fresh_interpreter_imports_without_cycles(import_stmt: str) -> None:
    """Subpackages import cleanly in a fresh Python process with no circular imports."""
    result = subprocess.run(
        [sys.executable, "-c", import_stmt],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_subpackage_symbols_match_legacy_module_aliases() -> None:
    """Subpackage exports resolve to the exact same objects as legacy aliases."""
    legacy_bm = importlib.import_module("kaiwu.torch_plugin.full_boltzmann_machine")
    legacy_qvae = importlib.import_module("kaiwu.torch_plugin.qvae")
    legacy_ep = importlib.import_module("kaiwu.torch_plugin.equilibrium_propagation")
    assert bm.BoltzmannMachine is legacy_bm.BoltzmannMachine
    assert bm.EquilibriumPropagation is legacy_ep.EquilibriumPropagation
    assert quantum_ai.QVAE is legacy_qvae.QVAE
