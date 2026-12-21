"""Configuration resolution: in-code defaults plus optional YAML overrides.

The installed wheel does not depend on project-root YAML files to run. YAML files
are explicit examples and experiment registrations; lookup order is:

1. the directory given by ``GPU_FORECASTING_CONFIGS``;
2. ``configs/`` under the current working directory;
3. ``configs/`` two levels above the package source (source tree/deliverable).

When YAML is missing, the frozen defaults in this module are used and
``config_source()["defaults_used"]`` is True.

``DEFAULTS["data"]["partitions"]`` stores inclusive Origin ranges. Gap Origins
separate Train from Validation and Validation from Historical Test, preventing
temporal leakage across those boundaries. QAC Fit (``qac_fit_origins``) and
Assessment (``assessment_origins``) are subsets of Validation separated by the
four-hour embargo (``qac_embargo_origins``); Fit must never be used as an
out-of-sample evaluation partition. Validation and Historical Test are
historically exposed ranges, not unseen data, so neither alone proves
generalization to unseen periods.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

CONFIG_FILES = (
    "data.yaml",
    "crbm.yaml",
    "gibbs.yaml",
    "sa.yaml",
    "baselines.yaml",
    "qac.yaml",
    "copula.yaml",
    "experiments.yaml",
)

DEFAULTS: dict = {
    "data": {
        "window": {"A10-P01": 24, "A100-P00": 12, "A800-P00": 12, "GPU1-P00": 12, "GPU2-P01": 24, "H800-P00": 12},
        "condition_dim": {"A10-P01": 443, "A100-P00": 227, "A800-P00": 227, "GPU1-P00": 227, "GPU2-P01": 443, "H800-P00": 227},
        "horizons": 4,
        "gpus": ["A10-P01", "A100-P00", "A800-P00", "GPU1-P00", "GPU2-P01", "H800-P00"],
        # Inclusive Origin-index ranges. Gaps separate Train/Validation and
        # Validation/Historical Test to prevent leakage; the QAC embargo separates
        # Fit from Assessment within Validation. Validation and Historical Test are
        # historically exposed ranges, not unseen data.
        "partitions": {
            "train_origins": [47, 3086],
            "validation_origins": [3091, 3748],
            "reused_primary_origins": [3549, 3748],
            "qac_fit_origins": [3091, 3417],
            "qac_embargo_origins": [3418, 3421],
            "assessment_origins": [3422, 3748],
            "historical_test_origins": [3753, 4412],
        },
        "target_definition": "hourly_peak_active_gcu",
        "bin_seconds": 3600,
    },
    "crbm": {
        "visible_dim": 28,
        "hidden_dim": 8,
        "states_per_horizon": 128,
        "bits_per_horizon": 7,
        "zero_state": 64,
        "parameter_init_scale": 0.01,
    },
    "gibbs": {
        "train_k": 5,
        "n_chains": 32,
        "samples_per_chain": 64,
        "burn_in": 200,
        "thinning": 10,
        "inference_samples": 2048,
        "seed": 42,
    },
    "sa": {
        "n_spins": 37,
        "initial_temperature": 1.0,
        "alpha": 0.5,
        "cutoff_temperature": 0.50000000005,
        "iterations_per_t": 256,
        "size_limit": 32,
        "process_num": 32,
        "executed_temperatures": [0.5],
        "effective_target_temperature": 1.0,
        "samples_per_call": 32,
        "calls_per_origin": 64,
        "training_samples_per_condition": 32,
        "training_calls_per_condition": 1,
        "kaiwu_expected_version": "1.4.4",
        "plugin_env": "GPU_FORECASTING_SA_SOLVER",
    },
    "baselines": {
        "persistence": {"residual_source": "train_only"},
        "ets": {"transform": "log1p_positive_normal"},
        "residual_lstm": {
            "hidden": 64,
            "layers": 2,
            "epochs": 10,
            "batch_size": 64,
            "lr": 0.001,
            "seed": 42,
            "torch_optional": True,
        },
    },
    "qac": {
        "algorithm_id": "QAC_V1",
        "nodes": [0.00, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.00],
        "shrinkage": 0.5,
        "pooled_horizons": 4,
        "per_horizon_maps": 0,
        "minimum_fit_pits": 1000,
        "fit_partition": "QAC_FIT_327",
        "assessment_partition": "ASSESSMENT_327",
    },
    "copula": {
        "module_id": "EMPIRICAL_DISTRIBUTIONAL_TRANSFORM_COPULA_V3_0",
        "enabled_by_default": False,
        "scenario_budget": 4096,
        "groups": 2,
        "marginal_source": "RESIDUAL_LSTM_PMF",
        "status": "OPTIONAL_HISTORICAL_EXPLORATORY_MODULE",
    },
    "experiments": {
        "EXP-01": {"name": "Mathematical correctness and energy mapping", "reproduction_levels": ["aggregate", "representative"]},
        "EXP-02": {"name": "Probabilistic sampling fidelity", "reproduction_levels": ["aggregate", "representative"]},
        "EXP-03": {"name": "SA negative phase and training diagnostics", "reproduction_levels": ["aggregate", "representative", "full"]},
        "EXP-04": {"name": "Training and inference route isolation", "reproduction_levels": ["aggregate", "representative", "full"]},
        "EXP-05": {"name": "Complete model predictive comparison", "reproduction_levels": ["aggregate", "rescore", "full"]},
        "EXP-06": {"name": "QAC probability calibration", "reproduction_levels": ["aggregate", "rescore", "representative"]},
        "EXP-07": {"name": "Joint prediction and tail risk", "reproduction_levels": ["aggregate", "representative"]},
        "EXP-08": {"name": "Composite performance and computational cost", "reproduction_levels": ["aggregate"]},
        "status": {
            "C5_D_D_ORIGINAL": "HOLD_MATERIAL_FORECAST_RISK",
            "FIDELITY_APPROXIMATION_WITH_OPEN_ITEM": True,
            "GPU1_FULL_TEST_FIDELITY_OPEN_ITEM": True,
            "QAC_JOINT_DISTRIBUTION": "NOT_ESTABLISHED",
            "PRODUCTION_ADMISSION": "NOT_ADMITTED",
            "QUANTUM_ADVANTAGE": "NOT_ESTABLISHED",
            "CUSTOMER_FINAL_ACCEPTANCE": "NOT_ESTABLISHED",
        },
    },
}


class ConfigError(RuntimeError):
    """Missing config file, invalid YAML or wrong key type."""


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def candidate_config_dirs() -> list[Path]:
    dirs = []
    env = os.environ.get("GPU_FORECASTING_CONFIGS")
    if env:
        dirs.append(Path(env).expanduser())
    dirs.append(Path.cwd() / "configs")
    dirs.append(Path(__file__).resolve().parents[2] / "configs")
    return dirs


def find_config_dir() -> Path | None:
    for d in candidate_config_dirs():
        if d.is_dir() and any((d / f).is_file() for f in CONFIG_FILES):
            return d
    return None


def load_yaml(name: str) -> dict:
    """Load a single YAML file; return an empty dict if it does not exist."""
    if not name.endswith(".yaml"):
        name = name + ".yaml"
    directory = find_config_dir()
    if directory is None:
        return {}
    path = directory / name
    if not path.is_file():
        return {}
    try:
        import yaml
    except Exception as exc:  # noqa: BLE001 - give a clear message when PyYAML is missing
        raise ConfigError("Reading YAML requires PyYAML; alternatively omit YAML and use the code defaults") from exc
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ConfigError(f"{path} top level must be a mapping")
    return payload


def load_config(section: str | None = None) -> dict:
    """Load the full configuration or one section, with YAML overriding code defaults."""
    name = "config" if section is None else section
    merged = copy.deepcopy(DEFAULTS)
    for fname in CONFIG_FILES:
        payload = load_yaml(fname)
        key = fname[:-5]
        if payload and key in merged:
            merged[key] = _merge(merged[key], payload)
        elif payload and key not in merged:
            merged[key] = payload
    if section is None:
        return merged
    if section not in merged:
        raise ConfigError(f"Unknown config section {section}")
    return merged[section]


def config_source() -> dict:
    """Return configuration resolution status for CLI and test records."""
    directory = find_config_dir()
    return {
        "config_dir": str(directory) if directory else None,
        "yaml_available": bool(directory),
        "files_present": sorted(p.name for p in directory.glob("*.yaml")) if directory else [],
        "defaults_used": directory is None,
    }


def results_root() -> Path:
    """Locate the results root directory: environment variable, current directory or source tree."""
    env = os.environ.get("GPU_FORECASTING_RESULTS")
    if env:
        return Path(env).expanduser()
    cwd = Path.cwd() / "results"
    if cwd.is_dir():
        return cwd
    tree = Path(__file__).resolve().parents[2] / "results"
    if tree.is_dir():
        return tree
    return cwd


def assets_root() -> Path:
    env = os.environ.get("GPU_FORECASTING_ASSETS")
    if env:
        return Path(env).expanduser()
    cwd = Path.cwd() / "assets"
    if cwd.is_dir():
        return cwd
    tree = Path(__file__).resolve().parents[2] / "assets"
    if tree.is_dir():
        return tree
    return cwd
