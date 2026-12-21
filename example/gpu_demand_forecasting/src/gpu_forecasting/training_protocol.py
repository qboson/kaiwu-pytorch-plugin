"""Frozen full-training protocol, asset assembly and step scheduling.

This module contains the pure protocol and asset-verification helpers shared by
the full 950-step training entry point.  Keeping them separate from the
runner makes the frozen constants and assembly contract reviewable without
changing training execution semantics.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .frozen_training import BATCH_SIZE as REPLAY_BATCH_SIZE, HIDDEN_DIM, VISIBLE_DIM
from .io import sha256_file

# ---------------------------------------------------------------------------
# Frozen protocol constants
# ---------------------------------------------------------------------------
SCHEMA = "P2_FINAL_B2_R1_FULL_TRAINING_V1"
CHECKPOINT_SCHEMA = "P2_FINAL_B2_R1_FULL_TRAINING_CHECKPOINT_V1"
ASSEMBLY_SCHEMA = "P2_FINAL_B2_R1_FULL_TRAINING_ASSET_ASSEMBLY_V1"

DV = VISIBLE_DIM
DH = HIDDEN_DIM
N_TRAIN = 3040
BATCH_SIZE = REPLAY_BATCH_SIZE  # 32
EPOCHS = 10
STEPS_PER_EPOCH = N_TRAIN // BATCH_SIZE  # 95
UPDATES = EPOCHS * STEPS_PER_EPOCH  # 950
LR = 0.01
K_CD = 5
SEEDS = (42, 43)
DEFAULT_SEED = 43
CHECKPOINT_STEPS = (0, 1, 10, 50, 100, 475, 950) + tuple(
    e * STEPS_PER_EPOCH for e in range(1, EPOCHS + 1)
)
DIAGNOSTIC_STEPS = (1, 10, 50, 100, 475, 950)

GPUS = (
    "A10-P01", "A100-P00", "A800-P00",
    "GPU1-P00", "GPU2-P01", "H800-P00",
)
GPU_LABEL = {
    "A10-P01": "A10",
    "A100-P00": "A100",
    "A800-P00": "A800",
    "GPU1-P00": "GPU1",
    "GPU2-P01": "GPU2",
    "H800-P00": "H800",
}
GPU_WINDOW = {
    "A10-P01": 24, "A100-P00": 12, "A800-P00": 12,
    "GPU1-P00": 12, "GPU2-P01": 24, "H800-P00": 12,
}
GPU_CONDITION_DIM = {
    "A10-P01": 443, "A100-P00": 227, "A800-P00": 227,
    "GPU1-P00": 227, "GPU2-P01": 443, "H800-P00": 227,
}

PARAM_ATTR = {
    "quadratic_coef": "W",
    "linear_bias": "linear_bias",
    "visible_condition_coef": "U",
    "hidden_condition_coef": "V",
}

STRATEGY_LABEL = {
    "gibbs": "GIBBS_CD5",
    "sa": "SA256_N32_RB",
}
STRATEGY_SOURCE = {
    "gibbs": "GIBBS_CD5_HISTORICAL_REFERENCE",
    "sa": "SA256_N32_VISIBLE_RB",
}
SA_CONFIG = {
    "initial_temperature": 1.0,
    "alpha": 0.5,
    "cutoff_temperature": 0.50000000005,
    "iterations_per_t": 256,
    "size_limit": 32,
    "process_num": 32,
    "samples_per_condition": 32,
    "calls_per_condition": 1,
    "n_spins": DV + DH + 1,
    "effective_temperature": 1.0,
}

MOCK_CLASSIFICATION = "MOCK_VISIBLE_RB_NOT_REAL_SA"
FROZEN_SAMPLE_CLASSIFICATION = "FROZEN_DIAGNOSTIC_SAMPLES_OFFLINE_ONLY"
REAL_SDK_CLASSIFICATION = "REAL_KAIWU_SA_CALL"

FULL_RUN_TOKEN = "EXECUTE_FULL_950_UPDATES"
DIAGNOSTIC_SLICE_TOKEN = "EXECUTE_DIAGNOSTIC_SLICE"
MAX_DIAGNOSTIC_SLICE_UPDATES = 20


class FullTrainingError(RuntimeError):
    """Protocol, asset, identity, or numeric error for the full training entry point."""


# ---------------------------------------------------------------------------
# Asset assembly: read-only references; no copying and no importing internal research source code
# ---------------------------------------------------------------------------
def package_assembly_path() -> Path:
    """Return the packaged assembly manifest if present, otherwise the source-tree assets copy."""
    candidates = []
    try:
        from importlib.resources import files as resource_files

        candidates.append(
            Path(str(resource_files("gpu_forecasting").joinpath(
                "data/full_training_assembly.json"
            )))
        )
    except Exception:  # noqa: BLE001
        pass
    candidates.append(
        Path(__file__).resolve().parents[2] / "assets" / "full_training_assembly.json"
    )
    for p in candidates:
        if p.is_file():
            return p
    return candidates[-1]


def load_assembly(path=None) -> dict:
    p = Path(path) if path is not None else package_assembly_path()
    if not p.is_file():
        raise FullTrainingError(
            f"Full-training asset assembly manifest not found: {p}; "
            "provide --assembly explicitly or set GPU_FORECASTING_ASSEMBLY"
        )
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise FullTrainingError(f"Assembly manifest is not valid JSON: {p}: {exc}") from exc
    if data.get("schema") != ASSEMBLY_SCHEMA:
        raise FullTrainingError(
            f"Unexpected assembly manifest schema: {data.get('schema')} != {ASSEMBLY_SCHEMA}"
        )
    if not isinstance(data.get("assets"), list):
        raise FullTrainingError("Assembly manifest is missing the assets list")
    return data


def resolve_research_root(explicit=None) -> Path:
    """Resolve the phase2 scientific asset root; accepts either phase2 or its parent directory."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    for key in ("GPU_FORECASTING_RESEARCH_ROOT", "GPU_FORECASTING_PHASE2_ROOT"):
        val = os.environ.get(key)
        if val:
            candidates.append(Path(val).expanduser())
    for raw in candidates:
        p = raw.resolve()
        if (p / "c5_d_c").is_dir():
            return p
        if (p / "phase2" / "c5_d_c").is_dir():
            return (p / "phase2").resolve()
    raise FullTrainingError(
        "Scientific phase2 asset root not found; set GPU_FORECASTING_RESEARCH_ROOT to point to "
        "research/qbm-gpu-demand-forecasting/phase2 (a data root, not an internal source import)"
    )


def _entry_matches(entry: dict, *, role=None, gpu=None, seed=None,
                   strategy=None, step=None) -> bool:
    if role is not None and entry.get("role") != role:
        return False
    if gpu is not None and entry.get("gpu") != gpu:
        return False
    if seed is not None and entry.get("seed") != int(seed):
        return False
    if strategy is not None and entry.get("strategy") != strategy:
        return False
    if step is not None and entry.get("step") != int(step):
        return False
    return True


def find_asset(assembly: dict, *, role: str, gpu=None, seed=None,
               strategy=None, step=None) -> dict:
    hits = [
        e for e in assembly["assets"]
        if _entry_matches(e, role=role, gpu=gpu, seed=seed,
                          strategy=strategy, step=step)
    ]
    if not hits:
        raise FullTrainingError(
            f"Assembly manifest is missing asset role={role} gpu={gpu} seed={seed} "
            f"strategy={strategy} step={step}"
        )
    if len(hits) > 1:
        raise FullTrainingError(
            f"Assembly manifest asset is not unique: role={role} gpu={gpu} seed={seed}"
        )
    return hits[0]


def asset_path(entry: dict, root: Path) -> Path:
    rel = entry.get("source_relative_path")
    if not rel:
        raise FullTrainingError(f"Asset {entry.get('asset_id')} is missing a relative path")
    p = (root / rel).resolve()
    if not p.is_file():
        raise FullTrainingError(f"Scientific asset does not exist: {p}")
    size = p.stat().st_size
    if int(entry.get("size_bytes", -1)) != size:
        raise FullTrainingError(
            f"Scientific asset size mismatch: {p} {size} != {entry.get('size_bytes')}"
        )
    sha = sha256_file(p)
    if sha != entry.get("sha256"):
        raise FullTrainingError(
            f"Scientific asset SHA256 mismatch: {p} {sha} != {entry.get('sha256')}"
        )
    return p


def verify_assembly(assembly: dict, root: Path) -> dict:
    records = []
    for entry in assembly["assets"]:
        p = asset_path(entry, root)
        records.append({
            "asset_id": entry["asset_id"],
            "role": entry["role"],
            "gpu": entry.get("gpu"),
            "seed": entry.get("seed"),
            "strategy": entry.get("strategy"),
            "step": entry.get("step"),
            "source_relative_path": entry["source_relative_path"],
            "size_bytes": p.stat().st_size,
            "sha256": entry["sha256"],
            "verified": True,
        })
    return {
        "schema": "P2_FINAL_B2_R1_TRAINING_ASSET_VERIFICATION_V1",
        "all_pass": True,
        "n_assets": len(records),
        "research_root": "<RESEARCH_PHASE2>",
        "records": records,
    }


# -----------------------------------------------------------------------------
# Protocol parsing and scheduling
# -----------------------------------------------------------------------------
def load_protocol(assembly: dict, root: Path) -> dict:
    entry = find_asset(assembly, role="PROTOCOL")
    path = asset_path(entry, root)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise FullTrainingError(f"Frozen training protocol is not valid JSON: {path}: {exc}") from exc
    return parse_training_protocol(payload, protocol_sha256=sha256_file(path))


def parse_training_protocol(payload: dict, *, protocol_sha256: str | None = None) -> dict:
    """Parse and lock the 950-step configuration; any constant drift fails explicitly."""
    hist = payload.get("historical_u0_identity") or {}
    common = payload.get("common_positive_phase") or {}
    check = payload.get("checkpointing") or {}
    training_data = payload.get("training_data") or {}
    if int(hist.get("batch_size", 0)) != BATCH_SIZE:
        raise FullTrainingError("Protocol batch_size is not 32")
    if int(hist.get("epochs", 0)) != EPOCHS:
        raise FullTrainingError("Protocol epochs is not 10")
    if int(hist.get("lr", -1.0) * 1000) != int(LR * 1000):
        raise FullTrainingError("Protocol lr is not 0.01")
    if hist.get("optimizer") != "SGD":
        raise FullTrainingError("Protocol optimizer is not SGD")
    if int(hist.get("k_cd", 0)) != K_CD:
        raise FullTrainingError("Protocol k_cd is not 5")
    if int(hist.get("Dv", 0)) != DV or int(hist.get("Dh", 0)) != DH:
        raise FullTrainingError("Protocol CRBM geometry is not 28+8")
    n_train = int(next(iter(training_data.values()))["n_train"]) if training_data else 0
    if n_train != N_TRAIN:
        raise FullTrainingError(f"Protocol n_train={n_train} is not {N_TRAIN}")
    updates = EPOCHS * STEPS_PER_EPOCH
    steps = tuple(int(x) for x in check.get("steps", ()))
    if not steps or 950 not in steps or 0 not in steps:
        raise FullTrainingError("Protocol checkpoint steps do not cover 0..950")
    if not common.get("same_for_all_strategies", False):
        raise FullTrainingError("Protocol does not declare a shared positive phase for all three strategies")
    return {
        "protocol_sha256": protocol_sha256,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "updates": updates,
        "lr": LR,
        "k_cd": K_CD,
        "optimizer": "SGD",
        "checkpoint_steps": steps,
        "diagnostic_steps": DIAGNOSTIC_STEPS,
        "n_train": N_TRAIN,
        "sa": dict(SA_CONFIG),
        "training_data": training_data,
        "historical_u0_identity": hist,
    }


def step_schedule(step: int) -> tuple[int, int, int]:
    """Map 1..950 to (epoch, batch, start index within the batch); 1-based step."""
    s = int(step)
    if s < 1 or s > UPDATES:
        raise FullTrainingError(f"step out of range: {s}")
    epoch = (s - 1) // STEPS_PER_EPOCH
    batch = (s - 1) % STEPS_PER_EPOCH
    return epoch, batch, batch * BATCH_SIZE


def checkpoint_steps() -> tuple[int, ...]:
    return tuple(sorted(set(CHECKPOINT_STEPS)))
