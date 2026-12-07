"""Offline regression tests for the MAIFS sparse regression walkthrough."""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest
import torch

from kaiwu import license as kaiwu_license

from example.maifs_sparse_regression.run_sparse_regression import (
    FEATURE_COUNT,
    SIGNAL_FEATURES,
    make_dataset,
    run_example,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "example" / "maifs_sparse_regression" / "run_sparse_regression.py"


def test_data_has_known_signal_and_uses_a_private_generator() -> None:
    """Check the exact noiseless relationship and independent seeded samples."""
    random_state = torch.get_rng_state().clone()
    inputs, targets = make_dataset(seed=7, sample_count=32, noise_std=0.0)
    repeated_inputs, repeated_targets = make_dataset(7, 32, 0.0)
    other_inputs, _ = make_dataset(8, 32, 0.0)

    assert inputs.shape == (32, FEATURE_COUNT)
    assert targets.shape == (32, 1)
    assert inputs.device.type == targets.device.type == "cpu"
    torch.testing.assert_close(
        targets[:, 0], 2 * inputs[:, 1] - 1.5 * inputs[:, 3] + inputs[:, 6]
    )
    assert torch.equal(inputs, repeated_inputs)
    assert torch.equal(targets, repeated_targets)
    assert not torch.equal(inputs, other_inputs)
    assert torch.equal(torch.get_rng_state(), random_state)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"seed": 2**64},
        {"seed": 0, "sample_count": 7},
        {"seed": 0, "noise_std": -0.1},
        {"seed": 0, "noise_std": float("nan")},
        {"seed": 0, "noise_std": float("inf")},
    ],
)
def test_data_validation(kwargs: dict[str, object]) -> None:
    """Reject invalid data settings before drawing samples."""
    with pytest.raises(ValueError):
        make_dataset(**kwargs)


def test_run_rejects_seed_without_room_for_test_set() -> None:
    """The held-out data uses the next representable seed."""
    with pytest.raises(ValueError, match="test seed"):
        run_example(2**64 - 1)


@pytest.mark.parametrize("seed", [0, 7, 23])
def test_recovers_signal_and_improves_held_out_error(seed: int) -> None:
    """The real local solver selects the known support and fits new samples."""
    result = run_example(seed)
    assert result["solver"] == "local_search"
    assert result["selected_features"] == list(SIGNAL_FEATURES)
    assert result["final_test_mse"] < 0.02
    assert result["final_test_mse"] < result["initial_test_mse"] * 0.01


def test_reproducibility_and_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """The full workflow needs no network and leaves the caller's RNG intact."""
    def reject_external_call(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the offline example attempted an external call")

    monkeypatch.setattr(socket.socket, "connect", reject_external_call)
    monkeypatch.setattr(kaiwu_license, "init", reject_external_call)
    monkeypatch.setattr(builtins, "input", reject_external_call)
    random_state = torch.get_rng_state().clone()
    first = run_example(7)
    second = run_example(7)
    assert first == second
    assert torch.equal(torch.get_rng_state(), random_state)


def test_command_line_runs_without_credentials() -> None:
    """Run the documented entry point without interactive input or credentials."""
    env = os.environ.copy()
    for key in ("KAIWU_USER_ID", "KAIWU_SDK_CODE", "LICENSE_USER_ID", "LICENSE_SDK_CODE"):
        env.pop(key, None)
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--seed", "7"],
        cwd=ROOT,
        env=env,
        input="",
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    result = json.loads(completed.stdout)
    assert result["selected_features"] == list(SIGNAL_FEATURES)
    assert result["final_test_mse"] < 0.02
