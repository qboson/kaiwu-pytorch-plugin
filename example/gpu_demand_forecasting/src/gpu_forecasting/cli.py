"""Command-line entry point: train / predict / calibrate / evaluate / reproduce.

By default only plans and asset-resolution results are printed; any training, prediction, or calibration write requires
explicit ``--execute``. Real SA SDK calls additionally require ``--allow-sdk``; a missing or unconfigured solver
fails explicitly rather than falling back silently. Full retraining or full-coverage prediction additionally requires
``--i-understand-cost``. Default commands do not start expensive computations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from . import ALGORITHM_VERSION, __version__

from .config import assets_root, config_source, load_config, results_root
from .io import read_json, sha256_file, utcnow, write_json
from .rescore import score_prediction_dir


def _print(message: str) -> None:
    print(message, flush=True)


def _json_print(payload: dict) -> None:
    _print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _require_execute(args, action: str) -> None:
    if not args.execute:
        _print(f"[PLAN] {action} not executed. Add --execute to run it for real.")
        raise SystemExit(0)


def _require_sdk(args, action: str) -> None:
    if not args.allow_sdk:
        _print(f"[BLOCKED] {action} requires the real SA SDK; add --allow-sdk explicitly and configure a solver plugin or install Kaiwu.")
        raise SystemExit(2)


def _require_full_cost(args, action: str) -> None:
    if not args.i_understand_cost:
        _print(f"[BLOCKED] {action} is a full reproduction and requires explicit --i-understand-cost.")
        raise SystemExit(3)


def _status_payload() -> dict:
    from .sa_ledger import CATEGORY_CAPS, HARD_CAP, PRIMARY_CAP
    from .samplers.kaiwu_sa import environment_status, license_status

    cfg = load_config()
    return {
        "package_version": __version__,
        "algorithm_version": ALGORITHM_VERSION,
        "config": config_source(),
        "results_root": str(results_root()),
        "sa_environment": environment_status(),
        "kaiwu_license": license_status(),
        "full_training": {
            "entry": "full-train",
            "formal_updates": 950,
            "batch_size": 32,
            "epochs": 10,
            "default_mode": "PLAN_ONLY",
            "default_execute": False,
            "short_replay_max_steps": 10,
            "real_sdk_calls_this_release": 0,
        },
        "sa_ledger": {
            "explicit_budget_config": True,
            "contract_registry": True,
            "default_budget": {
                "category_caps": dict(CATEGORY_CAPS),
                "primary_cap": int(PRIMARY_CAP),
                "hard_cap": int(HARD_CAP),
            },
            "note": (
                "Without --sa-budget-config the conservative default budget is used; "
                "full training/full-coverage prediction must explicitly provide a budget contract."
            ),
        },
        "status": cfg["experiments"]["status"],
        "expensive_compute_default": False,
    }


def command_status(args) -> int:
    _json_print(_status_payload())
    return 0


def _sa_solver(cfg: dict, *, allow_sdk: bool, purpose: str,
               ledger=None, ledger_category: str = "diagnostic_recovery",
               ledger_run_id: str | None = None):
    """Construct the SA solver: prefer an explicit plugin, then real Kaiwu; otherwise fail explicitly.

    The real Kaiwu path must carry a persistent ledger. In-memory mock/test
    modules (with no real module origin) can still run offline, but are explicitly
    labeled ``MOCK_OR_IN_MEMORY_KAIWU_MODULE`` and cannot pose as the real SDK.
    """
    from .samplers.kaiwu_sa import (
        KaiwuSAAdapter, KaiwuSDKBackend, SAConfig, SAUnavailableError,
        _kaiwu_module_origin, load_solver_plugin,
    )

    if not allow_sdk:
        raise SAUnavailableError("Real SA calls are not authorized; --allow-sdk is required")
    if ledger is not None and not ledger_run_id:
        raise SAUnavailableError("run_id is required when the SA ledger is enabled")
    sa_cfg = SAConfig.from_mapping(cfg, purpose=purpose)
    plugin = os.environ.get("GPU_FORECASTING_SA_SOLVER")
    if plugin:
        if ledger is None or not ledger_run_id:
            raise SAUnavailableError(
                "External SA solver plugin calls require a persistent SA ledger "
                "(--sa-ledger) and an active run id"
            )
        return KaiwuSAAdapter(
            load_solver_plugin(plugin),
            config=sa_cfg,
            identity="KAIWU_SA_EXTERNAL_PLUGIN",
            backend_name="EXTERNAL_PLUGIN",
            ledger=ledger,
            ledger_category=ledger_category,
            ledger_run_id=ledger_run_id,
        )
    try:
        expected = str(cfg.get("kaiwu_expected_version", "1.4.4"))
        if ledger is None and _kaiwu_module_origin() is not None:
            raise SAUnavailableError(
                "Real Kaiwu SDK calls require a persistent SA ledger (--sa-ledger); "
                "unregistered calls must not be issued"
            )
        backend = KaiwuSDKBackend(
            sa_cfg, expected_version=expected, ledger=ledger,
            ledger_category=ledger_category, ledger_run_id=ledger_run_id,
        )
        # The backend registers each real solve in the ledger; the adapter must not double-count.
        return KaiwuSAAdapter(
            backend.solve,
            config=sa_cfg,
            identity="KAIWU_SDK_SIMULATED_ANNEALING",
            backend_name="kaiwu.sampler.SimulatedAnnealingSampler",
            sdk_version=expected,
            sdk_origin=getattr(backend, "sdk_module_origin", None),
        )
    except SAUnavailableError as exc:
        raise SAUnavailableError(
            f"{exc}; set GPU_FORECASTING_SA_SOLVER to point to an offline/customer solver plugin"
        ) from exc


def _sa_budget_category(args) -> str:
    return str(getattr(args, "sa_budget_category", "diagnostic_recovery"))


def _sa_run_id(args, default: str) -> str:
    return str(getattr(args, "sa_run_id", None) or default)


def _load_sa_ledger(args):
    """Build the persistent ledger from CLI arguments; return None when not provided (offline path).

    An explicit ``--sa-budget-config`` uses a budget contract; otherwise the conservative
    default budget is retained. The historical research ledger is read and verified only when its path is explicitly provided via environment variable, and is not a
    fixed dependency of the customer software. After construction it must pass ``assert_usable``: incomplete INTENTs
    are closed conservatively as UNKNOWN_CONSERVATIVE, and unexplainable inconsistencies refuse to proceed.
    """
    path = getattr(args, "sa_ledger", None)
    if not path:
        return None
    from .sa_budget import ledger_kwargs, load_budget_config
    from .sa_ledger import SALedger

    config_path = getattr(args, "sa_budget_config", None)
    if config_path:
        config = load_budget_config(config_path)
        ledger = SALedger(path, **ledger_kwargs(config, software_version=__version__))
    else:
        history = os.environ.get("GPU_FORECASTING_HISTORY_LEDGER") or None
        ledger = SALedger(
            path,
            software_version=__version__,
            history_ledger_path=history,
            history_ledger_attempts=int(
                os.environ.get("GPU_FORECASTING_HISTORY_ATTEMPTS", "429312")
            ),
            history_ledger_sha256=(
                os.environ.get("GPU_FORECASTING_HISTORY_SHA256")
                or "265899ba3e2115bcc3cf2be0937306ab15508b8b345184e9747060cd2f71d355"
            ),
        )
    ledger.assert_usable(
        recover_pending=True,
        force_unknown=bool(getattr(args, "sa_ledger_force_unknown", False)),
        note="cli-open: conservative recovery before new SDK calls",
    )
    return ledger


def _require_budget_ledger(args, action: str) -> bool:
    """A budget config must be used together with a persistent ledger; not an error in plan mode."""
    if getattr(args, "sa_budget_config", None) and not getattr(args, "sa_ledger", None):
        _print(f"[BLOCKED] {action}: using --sa-budget-config also requires --sa-ledger.")
        return False
    return True


def _open_ledger(args, action: str):
    """Open the ledger and report clear errors; returns ``(ledger, returncode)``."""
    try:
        return _load_sa_ledger(args), None
    except Exception as exc:  # noqa: BLE001 - CLI must give a readable refusal reason
        _print(
            f"[ERROR] Failed to open ledger or budget config for {action}: "
            f"{type(exc).__name__}: {exc}"
        )
        return None, 2


def _training_config(cfg: dict, args, *, gpu: str):
    from .training import TrainingConfig

    data_cfg = cfg["data"]
    if gpu not in data_cfg["gpus"]:
        raise ValueError(f"Unknown GPU {gpu}")
    return TrainingConfig(
        backend=args.backend,
        k=int(args.k),
        lr=float(args.lr),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        seed=int(args.seed),
        gpu=gpu,
        sa_strategy=str(args.sa_strategy),
    )


def _load_frozen_orders(path, epochs: int | None = None):
    if not path:
        return None
    with np.load(path, allow_pickle=False) as z:
        keys = [f"epoch_{e}" for e in range(int(epochs))] if epochs else sorted(
            (k for k in z.files if k.startswith("epoch_")),
            key=lambda k: int(k.split("_")[1]),
        )
        try:
            return np.stack([np.asarray(z[k], dtype=np.int64) for k in keys], axis=0)
        except KeyError as exc:
            raise ValueError(f"orders file is missing {exc}") from exc


def command_train(args) -> int:
    cfg = load_config()
    backend = args.backend
    plan = {
        "command": "train",
        "backend": backend,
        "gpu": args.gpu,
        "data": args.data,
        "output_model": args.model_out,
        "orders": args.orders,
        "gibbs": cfg["gibbs"],
        "sa_training": {
            "samples_per_condition": int(cfg["sa"]["training_samples_per_condition"]),
            "calls_per_condition": int(cfg["sa"].get("training_calls_per_condition", 1)),
            "strategy": args.sa_strategy,
        } if backend == "sa" else None,
        "note": "Training does not start by default; it runs only with --execute. The SA backend additionally requires --allow-sdk.",
    }
    _json_print(plan)
    if backend == "sa":
        _require_sdk(args, "SA training")
    if args.full:
        _require_full_cost(args, "full training")
    _require_execute(args, "training")
    try:
        model_out = _guard_output_path(
            args.model_out, results_dir=results_root(), assets_dir=assets_root(),
        )
    except ValueError as exc:
        _print(f"[FAIL] {exc}")
        return 1
    args.model_out = str(model_out)
    if not args.data:
        _print("[ERROR] Training requires --data NPZ.")
        return 2

    from .crbm import CRBM, initialise_crbm
    from .data import load_origin_bundle_npz
    from .encoding import DDAHCodec
    from .training import encode_targets, train

    bundle = load_origin_bundle_npz(args.data)
    if args.codec:
        codec_path = Path(args.codec)
        if codec_path.suffix == ".npz":
            codec = DDAHCodec.load_npz(codec_path)
        else:
            codec = DDAHCodec.from_dict(read_json(codec_path))
    else:
        codec = None
    bits = bundle.bits
    if bits is None:
        if codec is None:
            _print("[ERROR] NPZ has no bits and --codec was not provided.")
            return 2
        bits = encode_targets(codec, bundle.targets, bundle.anchors)
    if args.init_model:
        model = CRBM.load(args.init_model)
    else:
        model = initialise_crbm(bundle.conditions.shape[1], seed=int(args.seed))
    if model.condition_dim != bundle.conditions.shape[1]:
        _print(f"[ERROR] Model condition dimension {model.condition_dim} does not match data {bundle.conditions.shape[1]}.")
        return 2
    tcfg = _training_config(cfg, args, gpu=args.gpu)
    orders = _load_frozen_orders(args.orders, tcfg.epochs)
    if not _require_budget_ledger(args, "training"):
        return 2
    ledger, ledger_rc = _open_ledger(args, "training")
    if ledger_rc is not None:
        return ledger_rc
    run_id = None
    if backend == "sa" and ledger is not None:
        run_id = _sa_run_id(
            args, f"GDF_TRAIN_{args.gpu}_S{int(args.seed)}"
        )
        steps_per_epoch = int(bits.shape[0] // tcfg.batch_size)
        n_updates = int(tcfg.epochs * steps_per_epoch)
        # The training loop drops trailing incomplete batches and invokes one
        # solver call per condition in each batch (batch_size calls per update).
        planned_calls = int(n_updates * tcfg.batch_size)
        ledger.begin_run(
            run_id=run_id, category=_sa_budget_category(args),
            planned_calls=planned_calls,
            metadata={
                "purpose": "CLIENT_SA_TRAINING",
                "gpu": args.gpu, "seed": int(args.seed),
                "epochs": int(tcfg.epochs), "batch_size": int(tcfg.batch_size),
                "updates": int(n_updates),
            },
        )
    try:
        solver = _sa_solver(
            cfg["sa"], allow_sdk=args.allow_sdk, purpose="training",
            ledger=ledger, ledger_category=_sa_budget_category(args),
            ledger_run_id=run_id,
        ) if backend == "sa" else None
        _, history = train(
            model, bits, bundle.conditions, config=tcfg, sa_solver=solver, orders=orders,
        )
    except Exception as exc:  # noqa: BLE001 - fail explicitly and preserve failure state
        _print(f"[FAIL] Training failed: {exc}")
        return 1
    out = Path(args.model_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    meta = {
        "schema": "GPU_FORECASTING_TRAINING_RUN_V2",
        "created_utc": utcnow(),
        "backend": backend,
        "gpu": args.gpu,
        "demonstration_only": args.init_model is None,
        "note": "Retraining via this command is a representative reproduction and does not replace the frozen V5.0 model or primary results.",
        "data": str(args.data),
        "init_model": str(args.init_model) if args.init_model else None,
        "orders": str(args.orders) if args.orders else None,
        "sa_training_config": {
            "samples_per_condition": tcfg.sa_samples_per_condition,
            "calls_per_condition": tcfg.sa_calls_per_condition,
            "strategy": tcfg.sa_strategy,
        } if backend == "sa" else None,
        "history": history,
        "model_sha256": model.parameter_sha256(),
    }
    write_json(out.with_suffix(".training.json"), meta)
    _print(f"[OK] Model written to {out}")
    return 0


def _prediction_config(cfg: dict, *, backend: str, inference_seed: int):
    from .forecasting import PredictionConfig
    from .samplers.gibbs import GibbsInferenceConfig
    from .samplers.kaiwu_sa import SAConfig

    gibbs = cfg["gibbs"]
    return PredictionConfig(
        backend=backend,
        n_samples=int(gibbs["inference_samples"]),
        seed=int(inference_seed),
        gibbs=GibbsInferenceConfig(
            n_chains=int(gibbs["n_chains"]),
            n_samples=int(gibbs["samples_per_chain"]),
            burn_in=int(gibbs["burn_in"]),
            thinning=int(gibbs["thinning"]),
            seed=int(inference_seed),
        ),
        sa=SAConfig.from_mapping(cfg["sa"], purpose="inference"),
    )


def _use_frozen_torch(args) -> bool:
    mode = getattr(args, "numerics", "auto")
    if mode == "numpy_float64":
        return False
    if mode == "frozen_float32":
        return True
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _guard_output_path(
    out,
    *,
    results_dir=None,
    assets_dir=None,
    require_generated: bool = False,
) -> Path:
    """Refuse writes to read-only frozen results, packaged assets, or non-generated paths under the results root.

    This guard uniformly covers all six commands and protects codecs, registries,
    and packaged read-only assets under ``assets/`` as well as frozen results
    under ``results/frozen``; new models, QAC maps, and replay evidence
    must never be written into those read-only locations.

    * Any output under ``<results>/frozen`` is rejected;
    * Any output under the assets root (read-only assets such as codecs/registry/QAC) is rejected;
    * An output inside the results root may only fall under ``<results>/generated``;
    * ``require_generated=True`` additionally requires the output to be under generated (used for
      official evidence directories in evaluate/reproduce).
    """
    p = Path(out).expanduser().resolve()
    results = Path(results_dir).expanduser().resolve() if results_dir is not None \
        else results_root().expanduser().resolve()
    frozen = (results / "frozen").resolve()
    if p == frozen or frozen in p.parents:
        raise ValueError(f"Output {p} is in the read-only frozen results directory {frozen}; overwriting frozen results is forbidden")
    assets = Path(assets_dir).expanduser().resolve() if assets_dir is not None \
        else assets_root().expanduser().resolve()
    if p == assets or assets in p.parents:
        raise ValueError(f"Output {p} is in the read-only assets directory {assets}; overwriting codecs/QAC/registry assets is forbidden")
    generated = (results / "generated").resolve()
    under_results = p == results or results in p.parents
    if under_results or require_generated:
        if p != generated and generated not in p.parents:
            raise ValueError(
                f"Output {p} must be under {generated}; new outputs inside the results root must not be written to "
                f"frozen results, raw predictions, or other non-generated directories"
            )
    return p


def _codec_registry_entry(codec_path) -> dict | None:
    """Find the codec's GPU registry entry by file SHA256; return None if unregistered."""
    from .config import assets_root

    index_path = assets_root() / "codecs" / "index.json"
    if not index_path.is_file():
        return None
    payload = read_json(index_path)
    digest = sha256_file(codec_path)
    for entry in payload.get("entries", []):
        if digest in (entry.get("npz_sha256"), entry.get("json_sha256")):
            return entry
    return None


def _validate_prediction_inputs(args, bundle, model, codec, codec_path) -> dict:
    """Input, model, codec, and GPU identity gate before prediction."""
    from .data import GPU_LABEL, GPU_ORDER

    origins = np.asarray(bundle.origins, dtype=np.int64).reshape(-1)
    if origins.size == 0:
        raise ValueError("Prediction data contains no Origins")
    if len(set(int(o) for o in origins)) != origins.size:
        raise ValueError("Prediction data Origins contain duplicates")
    conditions = np.asarray(bundle.conditions, dtype=np.float64)
    anchors = np.asarray(bundle.anchors, dtype=np.float64).reshape(-1)
    if conditions.ndim != 2 or conditions.shape[0] != origins.size:
        raise ValueError(f"conditions shape {conditions.shape} does not match the number of Origins")
    if anchors.size != origins.size:
        raise ValueError("anchors count does not match the number of Origins")
    if not np.all(np.isfinite(conditions)) or not np.all(np.isfinite(anchors)):
        raise ValueError("conditions or anchors contain non-finite values")
    targets = getattr(bundle, "targets", None)
    if targets is not None:
        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape != (origins.size, 4) or not np.all(np.isfinite(targets)):
            raise ValueError(f"targets shape must be [{origins.size},4] and finite")
    if args.gpu not in GPU_ORDER:
        raise ValueError(f"Unknown GPU {args.gpu!r}; expected one of {GPU_ORDER}")
    gpu_name = str(bundle.gpu)
    if gpu_name in GPU_ORDER and gpu_name != args.gpu:
        raise ValueError(f"Data GPU {gpu_name} does not match --gpu {args.gpu}")
    if model.num_visible != 28 or model.num_hidden != 8:
        raise ValueError(
            f"Model visible/hidden dimensions {model.num_visible}/{model.num_hidden} are not 28/8"
        )
    entry = _codec_registry_entry(codec_path)
    if entry is None:
        raise ValueError(
            f"Codec {codec_path} is not registered in assets/codecs/index.json; "
            "cannot verify GPU identity"
        )
    if str(entry.get("gpu")) != args.gpu:
        raise ValueError(
            f"Codec registered GPU {entry.get('gpu')} does not match --gpu {args.gpu}"
        )
    centres = np.ascontiguousarray(codec.centres, dtype=np.int64)
    from .io import sha256_array
    centres_sha = sha256_array(centres)
    if str(entry.get("centres_sha256")) != centres_sha:
        raise ValueError("Codec centres SHA256 does not match the registered identity")
    return {
        "input_origins": int(origins.size),
        "gpu_label": GPU_LABEL[args.gpu],
        "codec": {
            "path": str(codec_path),
            "sha256": sha256_file(codec_path),
            "centres_sha256": centres_sha,
            "gpu": str(entry.get("gpu")),
            "gpu_label": str(entry.get("gpu_label")),
        },
    }


def _predict_origins(args, *, backend: str, max_origins: int) -> dict:
    from .crbm import CRBM
    from .data import load_origin_bundle_npz
    from .encoding import DDAHCodec
    from .forecasting import predict_origin, sample_paths_to_npz_fields
    from .io import sha256_array

    bundle = load_origin_bundle_npz(args.data)
    codec_path = Path(args.codec)
    codec = DDAHCodec.load_npz(codec_path) if codec_path.suffix == ".npz" else \
        DDAHCodec.from_dict(read_json(codec_path))
    model = CRBM.load(args.model)
    if model.condition_dim != bundle.conditions.shape[1]:
        raise ValueError(
            f"Model condition dimension {model.condition_dim} does not match data {bundle.conditions.shape[1]}"
        )
    input_gate = _validate_prediction_inputs(args, bundle, model, codec, codec_path)
    assert_gpu = input_gate["gpu_label"]

    cfg = load_config()
    pcfg = _prediction_config(cfg, backend=backend, inference_seed=int(args.seed))
    frozen_torch = backend == "gibbs" and _use_frozen_torch(args)
    total = int(bundle.origins.size)
    n = total if int(max_origins) <= 0 else min(int(max_origins), total)
    if not _require_budget_ledger(args, "prediction"):
        raise ValueError("Using --sa-budget-config also requires --sa-ledger")
    try:
        ledger = _load_sa_ledger(args)
    except Exception as exc:  # noqa: BLE001 - explicitly failed by the command layer
        raise ValueError(f"Failed to open ledger or budget config: {exc}") from exc
    run_id = None
    if backend == "sa" and ledger is not None:
        run_id = _sa_run_id(
            args, f"GDF_PRED_{args.gpu}_T{int(args.training_seed)}_I{int(args.seed)}"
        )
        ledger.begin_run(
            run_id=run_id, category=_sa_budget_category(args),
            planned_calls=int(n * pcfg.sa.calls_per_origin),
            metadata={
                "purpose": "CLIENT_REAL_SA_PREDICTION",
                "gpu": args.gpu,
                "n_origins": int(n),
                "training_seed": int(args.training_seed),
                "inference_seed": int(args.seed),
                "samples_per_call": int(pcfg.sa.samples_per_call),
                "calls_per_origin": int(pcfg.sa.calls_per_origin),
            },
        )
    solver = _sa_solver(
        cfg["sa"], allow_sdk=args.allow_sdk, purpose="inference",
        ledger=ledger, ledger_category=_sa_budget_category(args),
        ledger_run_id=run_id,
    ) if backend == "sa" else None
    out = _guard_output_path(
        args.out, results_dir=results_root(), assets_dir=assets_root(),
    )
    out.mkdir(parents=True, exist_ok=True)
    coverage_status = "FULL" if n == total else "PARTIAL_EXPLICIT"
    expected_samples = int(pcfg.n_samples)
    sa_calls_per_origin = int(solver.config.calls_per_origin) if solver is not None else 0
    sa_samples_per_call = int(solver.config.samples_per_call) if solver is not None else 0
    index = []
    for i in range(n):
        origin = int(bundle.origins[i])
        if backend == "gibbs":
            from .forecasting import predict_origin_gibbs

            result = predict_origin_gibbs(
                model, bundle.conditions[i], codec=codec,
                anchor=float(bundle.anchors[i]), config=pcfg, gpu=args.gpu,
                training_seed=int(args.training_seed), origin=origin,
                frozen_torch_float32=frozen_torch,
            )
        else:
            result = predict_origin(
                model, bundle.conditions[i], codec=codec, anchor=float(bundle.anchors[i]),
                config=pcfg, solver=solver, gpu=args.gpu,
                training_seed=int(args.training_seed), origin=origin,
            )
        values = np.asarray(result["values"], dtype=np.float64)
        bits = np.asarray(result["bits"], dtype=np.float64)
        codes = np.asarray(result["codes"], dtype=np.int64)
        if values.shape != (expected_samples, 4):
            raise ValueError(f"Origin {origin} values shape {values.shape} != [{expected_samples},4]")
        if bits.shape != (expected_samples, 28):
            raise ValueError(f"Origin {origin} bits shape {bits.shape} != [{expected_samples},28]")
        if codes.shape != (expected_samples, 4):
            raise ValueError(f"Origin {origin} codes shape {codes.shape} != [{expected_samples},4]")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Origin {origin} values contain non-finite values")
        fields = sample_paths_to_npz_fields(result)
        file_name = f"ORIGIN_{origin:06d}.npz"
        np.savez_compressed(
            out / file_name,
            # Physical samples are written as float64: codes/anchor are frozen, and writing float32 would
            # lose about 1e-4 precision and flip interval/coverage metrics at boundaries.
            values=np.asarray(result["values"], dtype=np.float64),
            bits=np.asarray(fields["bits"], dtype=np.int8),
            codes=np.asarray(fields["codes"], dtype=np.int16),
            origin=np.asarray([origin]),
            anchor=np.asarray([float(bundle.anchors[i])]),
        )
        index.append({
            "origin": origin,
            "file": file_name,
            "samples": int(values.shape[0]),
            "sha256": sha256_file(out / file_name),
            "size_bytes": int((out / file_name).stat().st_size),
            "anchor": float(bundle.anchors[i]),
            "values_sha256": sha256_array(values),
            "bits_sha256": sha256_array(bits),
            "seed_basis": result["meta"].get("seed_basis"),
            "numerics": result["meta"].get("numerics"),
            "solver_identity": result["meta"].get("algorithm"),
            "solver_backend_name": result["meta"].get("backend_name"),
            "solver_classification": result["meta"].get("solver_classification"),
        })

    if solver is not None:
        expected_calls = n * sa_calls_per_origin
        expected_returned = expected_calls * sa_samples_per_call
        if int(solver.calls) != expected_calls:
            raise ValueError(
                f"SA call count {solver.calls} != expected {expected_calls}"
            )
        if int(solver.samples) != expected_returned:
            raise ValueError(
                f"SA sample count {solver.samples} != expected {expected_returned}"
            )
        if int(solver.failures) != 0:
            raise ValueError(f"SA failure count {solver.failures} is non-zero; prediction results must not be marked successful")
        if solver.solver_classification != "REAL_KAIWU_SDK":
            _print(
                f"[INFO] SA solver identity: {solver.solver_classification}; "
                "mock/plugin results must not be labeled as real Kaiwu SDK reproduction."
            )

    model_record = {
        "path": str(args.model),
        "sha256": sha256_file(args.model),
        "params_sha256": model.parameter_sha256(),
        "condition_dim": int(model.condition_dim),
        "num_visible": int(model.num_visible),
        "num_hidden": int(model.num_hidden),
    }
    meta = {
        "schema": "GPU_FORECASTING_PREDICTION_RUN_V2",
        "created_utc": utcnow(),
        "backend": backend,
        "gpu": args.gpu,
        "gpu_label": assert_gpu,
        "training_seed": int(args.training_seed),
        "inference_seed": int(args.seed),
        "numerics": "TORCH_FLOAT32_M2A_SEQUENCE" if frozen_torch else "NUMPY_FLOAT64",
        "n_origins": int(n),
        "n_input_origins": total,
        "samples_per_origin": expected_samples,
        "sample_budget": expected_samples,
        "coverage": {
            "input_origins": total,
            "completed_origins": int(n),
            "coverage_status": coverage_status,
            "claims_full_coverage": coverage_status == "FULL",
            "partial_reason": None if coverage_status == "FULL" else "max_origins",
        },
        "demonstration_only": args.model_is_demo if hasattr(args, "model_is_demo") else False,
        "input_gate": input_gate,
        "model": model_record,
        "sa_solver": {
            "identity": getattr(solver, "identity", None),
            "backend_name": getattr(solver, "backend_name", None),
            "sdk_version": getattr(solver, "sdk_version", None),
            "sdk_origin": getattr(solver, "sdk_origin", None),
            "solver_classification": getattr(solver, "solver_classification", None),
            "calls": int(getattr(solver, "calls", 0)),
            "samples": int(getattr(solver, "samples", 0)),
            "failures": int(getattr(solver, "failures", 0)),
            "calls_per_origin": sa_calls_per_origin,
            "samples_per_call": sa_samples_per_call,
            "expected_calls": int(n * sa_calls_per_origin) if solver is not None else 0,
            "expected_samples": int(n * sa_calls_per_origin * sa_samples_per_call)
            if solver is not None else 0,
        } if solver is not None else None,
        "index": index,
        "note": ("New predictions are written to results/generated or an explicit output directory; "
                 "frozen predictions, frozen results, or model weights are not overwritten."),
    }
    write_json(out / "PREDICTION_RUN.json", meta)
    if coverage_status != "FULL":
        _print(
            f"[INFO] Prediction covers {n}/{total} input Origins (PARTIAL_EXPLICIT); "
            "this result must not be described as a full reproduction."
        )
    _print(f"[OK] Wrote {n} Origin predictions to {out}")
    return meta


def command_predict(args) -> int:
    cfg = load_config()
    plan = {
        "command": "predict",
        "backend": args.backend,
        "gpu": args.gpu,
        "data": args.data,
        "model": args.model,
        "output": args.out,
        "training_seed": args.training_seed,
        "inference_seed": args.seed,
        "samples_per_origin": int(cfg["gibbs"]["inference_samples"]),
        "numerics": args.numerics,
        "note": "Prediction does not start by default; the SA backend requires --allow-sdk.",
    }
    _json_print(plan)
    if args.backend == "sa":
        _require_sdk(args, "SA prediction")
    _require_execute(args, "prediction")
    for required in (args.data, args.model, args.codec, args.out):
        if not required:
            _print("[ERROR] predict requires --data, --model, --codec, and --out.")
            return 2
    args.model_is_demo = False
    try:
        _predict_origins(args, backend=args.backend, max_origins=int(args.max_origins))
    except Exception as exc:  # noqa: BLE001 - fail explicitly and preserve failure state
        _print(f"[FAIL] Prediction failed: {exc}")
        return 1
    return 0


def command_calibrate(args) -> int:
    plan = {
        "command": "calibrate",
        "input": args.input,
        "output": args.out,
        "algorithm": load_config("qac")["algorithm_id"],
        "note": "QAC calibrates marginals only; fixed nodes and shrinkage, with no search and no joint-distribution fitting.",
    }
    _json_print(plan)
    _require_execute(args, "calibration")
    try:
        out = _guard_output_path(
            args.out, results_dir=results_root(), assets_dir=assets_root(),
        )
    except ValueError as exc:
        _print(f"[FAIL] {exc}")
        return 1
    if not args.input or not args.out:
        _print("[ERROR] calibrate requires --input (PIT JSON) and --out.")
        return 2
    args.out = str(out)
    payload = read_json(args.input)
    if not isinstance(payload, dict) or "f_less" not in payload or "jump" not in payload:
        _print("[ERROR] Input must be JSON containing f_less/jump arrays.")
        return 2
    from .calibration import fit_raw_map

    qcfg = load_config("qac")
    fitted = fit_raw_map(
        np.asarray(payload["f_less"], dtype=np.float64),
        np.asarray(payload["jump"], dtype=np.float64),
        tuple(float(x) for x in qcfg["nodes"]),
        shrinkage=float(qcfg["shrinkage"]),
        minimum_fit_pits=int(qcfg["minimum_fit_pits"]),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fitted["created_utc"] = utcnow()
    write_json(out, fitted)
    _print(f"[OK] QAC map written to {out}")
    return 0


def command_frozen_replay(args) -> int:
    """Single-step/short-sequence source-anchored replay of frozen scientific training (issues no real SDK calls)."""
    plan = {
        "command": "frozen-replay",
        "strategy": args.strategy,
        "run_dir": args.run_dir,
        "derived_dir": args.derived_dir,
        "codec": args.codec,
        "orders": args.orders,
        "steps": args.steps,
        "output": args.out,
        "formal_training_updates": 0,
        "note": "Reads frozen checkpoint, RNG, orders, and diagnostics; only replays 1..10 steps and does not retrain the formal model.",
    }
    _json_print(plan)
    _require_execute(args, "frozen training replay")
    try:
        out = _guard_output_path(
            args.out, results_dir=results_root(), assets_dir=assets_root(),
        )
    except ValueError as exc:
        _print(f"[FAIL] {exc}")
        return 1
    args.out = str(out)
    from .frozen_training import run_frozen_replay

    if not args.run_dir or not args.derived_dir:
        _print("[ERROR] frozen-replay requires --run-dir and --derived-dir.")
        return 2
    try:
        result = run_frozen_replay(
            args.run_dir,
            args.derived_dir,
            strategy=args.strategy,
            max_steps=int(args.steps),
            codec_path=args.codec,
            orders_path=args.orders,
        )
    except Exception as exc:  # noqa: BLE001 - fail explicitly, no silent fallback
        _print(f"[FAIL] Frozen training replay failed: {exc}")
        return 1
    out = Path(args.out)
    write_json(out, result)
    _json_print(result)
    _print(f"[OK] Frozen training replay evidence written to {out}")
    return 0 if result["classification"] == "BYTE_EXACT" else 1


def command_full_train(args) -> int:
    """Full 950-step frozen scientific training entry point; by default only prints the plan and cost."""
    from .frozen_training import FrozenReplayError
    from .full_training import (
        DIAGNOSTIC_SLICE_TOKEN,
        FULL_RUN_TOKEN,
        FullTrainingError,
        default_output_dir,
        plan_full_training,
        run_full_training,
    )

    out = Path(args.out) if args.out else default_output_dir(
        args.gpu, args.strategy, int(args.seed)
    )
    try:
        out = _guard_output_path(
            out, results_dir=results_root(), assets_dir=assets_root(),
            require_generated=True,
        )
    except ValueError as exc:
        _print(f"[FAIL] {exc}")
        return 1
    plan = plan_full_training(
        gpu=args.gpu, strategy=args.strategy, seed=int(args.seed),
        output_dir=out, sa_provider=args.sa_provider,
    )
    _json_print(plan)
    if not args.execute:
        _print("[PLAN] full-train not executed. Formal 950-step training requires --execute, cost confirmation, and a token.")
        return 0
    if args.max_updates is not None and not args.diagnostic_slice:
        _print("[BLOCKED] --max-updates is only for diagnostic slices and requires --diagnostic-slice.")
        return 2
    if args.max_updates is None and not args.i_understand_full_cost:
        _print("[BLOCKED] Formal 950-step training requires explicit --i-understand-full-cost.")
        return 3
    if args.strategy == "sa" and args.max_updates is None and args.sa_provider != "real_sdk":
        _print("[BLOCKED] Formal 950-step SA training requires --sa-provider real_sdk.")
        return 4
    if args.strategy == "sa" and args.sa_provider == "real_sdk" and not args.allow_real_sdk:
        _print("[BLOCKED] Real SA training requires explicit --allow-real-sdk.")
        return 4
    if not _require_budget_ledger(args, "full training"):
        return 2
    ledger, ledger_rc = _open_ledger(args, "full training")
    if ledger_rc is not None:
        return ledger_rc
    if args.strategy == "sa" and args.sa_provider == "real_sdk" and ledger is None:
        _print("[BLOCKED] Real SA training requires a persistent --sa-ledger ledger.")
        return 4
    token = FULL_RUN_TOKEN if args.max_updates is None else DIAGNOSTIC_SLICE_TOKEN
    if args.confirm_token != token:
        _print(f"[BLOCKED] Confirmation token must be {token}.")
        return 5
    try:
        result = run_full_training(
            gpu=args.gpu, strategy=args.strategy, seed=int(args.seed),
            assembly_path=args.assembly, research_root=args.research_root,
            output_dir=out, execute=True, confirm_token=args.confirm_token,
            i_understand_full_cost=bool(args.i_understand_full_cost),
            diagnostic_slice=bool(args.diagnostic_slice),
            max_updates=args.max_updates,
            sa_provider=args.sa_provider,
            allow_real_sdk=bool(args.allow_real_sdk),
            resume=bool(args.resume),
            anchor_mode=args.anchor_mode,
            torch_threads=args.torch_threads,
            sa_ledger=ledger,
            sa_budget_category=_sa_budget_category(args),
            sa_run_id=_sa_run_id(
                args,
                f"GDF_FULLTRAIN_{args.gpu}_{args.strategy}_S{int(args.seed)}"
                + (f"_DIAG{int(args.max_updates)}" if args.max_updates else ""),
            ),
        )
    except (FullTrainingError, FrozenReplayError) as exc:
        _print(f"[FAIL] Full training failed: {exc}")
        return 1
    _json_print(result)
    return 0


def command_evaluate(args) -> int:
    root = Path(args.results_root) if args.results_root else results_root()
    out = Path(args.out) if args.out else root / "generated" / "evaluate"
    try:
        out = _guard_output_path(
            out, results_dir=root, assets_dir=assets_root(),
            require_generated=True,
        )
    except ValueError as exc:
        _print(f"[FAIL] {exc}")
        return 1
    _print(f"[INFO] frozen root directory: {root}")
    if not args.execute:
        _print("[PLAN] evaluate will re-aggregate frozen tables, verify the manifest, and optionally rescore predictions.")
        _print("[PLAN] Success requires all checks on frozen assets and manifest to pass; add --execute to run.")
        return 0
    if bool(args.predictions) != bool(args.labels):
        _print("[ERROR] Prediction rescoring requires both --predictions and --labels.")
        return 2

    from .evaluation import check_frozen_manifest, verify_frozen_tables

    exp05 = root / "frozen" / "EXP-05"
    manifest = root / "manifest.json"
    result = {"schema": "GPU_FORECASTING_EVALUATION_RUN_V2", "created_utc": utcnow()}
    gates = []
    try:
        if (exp05 / "A3_PER_ORIGIN_METRICS.npz").is_file():
            result["frozen_table_recheck"] = verify_frozen_tables(exp05, out)
        else:
            result["frozen_table_recheck"] = {
                "status": "MISSING_PER_ORIGIN_ASSET", "all_pass": False,
            }
    except Exception as exc:  # noqa: BLE001 - explicit failure state
        result["frozen_table_recheck"] = {
            "status": "FAIL", "all_pass": False, "error": f"{type(exc).__name__}: {exc}",
        }
    frozen_ok = bool(result["frozen_table_recheck"].get("all_pass", False))
    gates.append({"name": "frozen_table_recheck", "status": "PASS" if frozen_ok else "FAIL"})

    if manifest.is_file():
        try:
            result["manifest_check"] = check_frozen_manifest(root / "frozen", manifest)
        except Exception as exc:  # noqa: BLE001
            result["manifest_check"] = {
                "status": "FAIL", "all_pass": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    else:
        result["manifest_check"] = {
            "status": "MANIFEST_ABSENT", "all_pass": False, "n_entries": 0,
        }
    result["manifest_check"]["n_entries"] = int(result["manifest_check"].get("n_entries", 0))
    manifest_ok = bool(result["manifest_check"].get("all_pass", False)) \
        and result["manifest_check"]["n_entries"] > 0
    result["manifest_check"].setdefault("status", "PASS" if manifest_ok else "FAIL")
    gates.append({
        "name": "frozen_manifest", "status": "PASS" if manifest_ok else "FAIL",
        "n_entries": result["manifest_check"]["n_entries"],
    })

    if args.predictions and args.labels:
        try:
            summary = _score_prediction_dir(
                Path(args.predictions), Path(args.labels), out / "rescore",
                support_path=args.support, qac_maps_path=args.qac_maps,
                high_threshold=args.high_threshold, allow_partial=args.allow_partial,
                manifest_path=args.prediction_manifest,
            )
            result["prediction_rescore"] = {k: summary[k] for k in (
                "schema", "n_origins", "coverage", "support", "qac", "joint",
                "metrics_native", "metrics_grid", "metrics_qac_native",
                "metrics_qac_grid", "all_pass",
            )}
        except Exception as exc:  # noqa: BLE001 - gate failures must be explicit
            result["prediction_rescore"] = {
                "status": "FAIL", "all_pass": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        rescore_ok = bool(result["prediction_rescore"].get("all_pass", False))
        gates.append({"name": "prediction_rescore", "status": "PASS" if rescore_ok else "FAIL"})

    result["gates"] = gates
    result["all_pass"] = all(g["status"] == "PASS" for g in gates)
    write_json(out / "EVALUATION_RUN.json", result)
    _json_print(result)
    return 0 if result["all_pass"] else 1


def _score_prediction_dir(
    predictions: Path,
    labels_path: Path,
    out: Path,
    *,
    support_path=None,
    qac_maps_path=None,
    high_threshold=None,
    allow_partial: bool = False,
    manifest_path=None,
) -> dict:
    """Guard the output path and delegate rescoring to :mod:`gpu_forecasting.rescore`."""
    out = _guard_output_path(
        out, results_dir=results_root(), assets_dir=assets_root(),
    )
    return score_prediction_dir(
        predictions, labels_path, out,
        support_path=support_path, qac_maps_path=qac_maps_path,
        high_threshold=high_threshold, allow_partial=allow_partial,
        manifest_path=manifest_path,
    )


def command_reproduce(args) -> int:
    levels = ("aggregate", "rescore", "representative", "full")
    if args.level not in levels:
        _print(f"[ERROR] Unknown reproduction level {args.level}")
        return 2
    root = Path(args.results_root) if args.results_root else results_root()
    out = Path(args.out) if args.out else root / "generated" / "reproduce"
    try:
        out = _guard_output_path(
            out, results_dir=root, assets_dir=assets_root(),
            require_generated=True,
        )
    except ValueError as exc:
        _print(f"[FAIL] {exc}")
        return 1
    plan = {
        "command": "reproduce",
        "level": args.level,
        "frozen_root": str(root / "frozen"),
        "output": str(out),
        "levels_explained": {
            "aggregate": "Re-aggregate frozen per-Origin scores without reading raw predictions.",
            "rescore": "Rescore from raw predictions; requires a manifest, --predictions, and --labels.",
            "representative": "Rerun the real algorithm on a small number of Origins; requires data/model/codec.",
            "full": "Rerun predictions over the full scope with the given partition and model; only genuine full coverage may be called full.",
        },
    }
    _json_print(plan)
    if args.level == "aggregate":
        from .evaluation import check_frozen_manifest, verify_frozen_tables

        exp05 = root / "frozen" / "EXP-05"
        manifest = root / "manifest.json"
        result = {
            "schema": "GPU_FORECASTING_REPRODUCTION_AGGREGATE_V2",
            "created_utc": utcnow(),
            "level": "aggregate",
            "honesty_note": "This level only re-aggregates per-Origin scores; it is neither rescoring from raw predictions nor rerunning the algorithm.",
        }
        try:
            result["frozen_table_recheck"] = (
                verify_frozen_tables(exp05, out)
                if (exp05 / "A3_PER_ORIGIN_METRICS.npz").is_file()
                else {"status": "MISSING_PER_ORIGIN_ASSET", "all_pass": False}
            )
        except Exception as exc:  # noqa: BLE001
            result["frozen_table_recheck"] = {
                "status": "FAIL", "all_pass": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        if manifest.is_file():
            try:
                result["manifest_check"] = check_frozen_manifest(root / "frozen", manifest)
            except Exception as exc:  # noqa: BLE001
                result["manifest_check"] = {
                    "status": "FAIL", "all_pass": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        else:
            result["manifest_check"] = {
                "status": "MANIFEST_ABSENT", "all_pass": False, "n_entries": 0,
            }
        result["manifest_check"]["n_entries"] = int(
            result["manifest_check"].get("n_entries", 0)
        )
        frozen_ok = bool(result["frozen_table_recheck"].get("all_pass", False))
        manifest_ok = bool(result["manifest_check"].get("all_pass", False)) \
            and result["manifest_check"]["n_entries"] > 0
        result["gates"] = [
            {"name": "frozen_table_recheck", "status": "PASS" if frozen_ok else "FAIL"},
            {"name": "frozen_manifest", "status": "PASS" if manifest_ok else "FAIL",
             "n_entries": result["manifest_check"]["n_entries"]},
        ]
        result["all_pass"] = frozen_ok and manifest_ok
        write_json(out / "REPRODUCTION_AGGREGATE.json", result)
        _json_print(result)
        return 0 if result["all_pass"] else 1

    if args.level == "rescore":
        _require_execute(args, "rescoring")
        if not args.predictions or not args.labels:
            _print("[ERROR] rescore requires a --predictions directory and a --labels NPZ.")
            return 2
        try:
            summary = _score_prediction_dir(
                Path(args.predictions), Path(args.labels), out / "rescore",
                support_path=args.support, qac_maps_path=args.qac_maps,
                high_threshold=args.high_threshold, allow_partial=args.allow_partial,
                manifest_path=args.prediction_manifest,
            )
        except Exception as exc:  # noqa: BLE001 - gate failure returned explicitly
            _print(f"[FAIL] Rescoring failed: {type(exc).__name__}: {exc}")
            return 1
        _json_print(summary)
        return 0 if summary.get("all_pass", False) else 1

    if args.level == "representative":
        _require_execute(args, "representative reproduction")
        n = int(args.max_origins) if args.max_origins > 0 else 4
        try:
            meta = _predict_origins(args, backend=args.backend, max_origins=n)
        except Exception as exc:  # noqa: BLE001
            _print(f"[FAIL] Representative reproduction failed: {type(exc).__name__}: {exc}")
            return 1
        coverage = meta["coverage"]
        result = {
            "schema": "GPU_FORECASTING_REPRODUCTION_REPRESENTATIVE_V2",
            "created_utc": utcnow(),
            "level": "representative",
            "backend": args.backend,
            "n_origins": meta["n_origins"],
            "coverage": coverage,
            "claims_full_coverage": coverage["claims_full_coverage"],
            "note": "Representative reproduction covers only the specified Origin subset and is not a full benchmark result.",
        }
        write_json(out / "REPRODUCTION_REPRESENTATIVE.json", result)
        _json_print(result)
        return 0

    # full: real full-prediction path; explicit cost confirmation is required, and results must declare actual coverage.
    _require_full_cost(args, "full reproduction")
    _require_execute(args, "full reproduction")
    try:
        meta = _predict_origins(args, backend=args.backend, max_origins=int(args.max_origins))
    except Exception as exc:  # noqa: BLE001
        _print(f"[FAIL] Full reproduction failed: {type(exc).__name__}: {exc}")
        return 1
    coverage = meta["coverage"]
    full = bool(coverage["claims_full_coverage"])
    result = {
        "schema": "GPU_FORECASTING_REPRODUCTION_FULL_V2",
        "created_utc": utcnow(),
        "level": "full",
        "backend": args.backend,
        "n_origins": meta["n_origins"],
        "coverage": coverage,
        "claims_full_coverage": full,
        "status": "FULL_COVERAGE" if full else "PARTIAL_EXPLICIT_NOT_FULL",
        "note": ("Full-prediction reproduction complete; no retraining and no changes to frozen results."
                 if full else
                 "Only a subset of input Origins was actually covered; must not be described as a full reproduction."),
    }
    write_json(out / "REPRODUCTION_FULL.json", result)
    _json_print(result)
    if full:
        return 0
    if bool(getattr(args, "allow_partial", False)):
        _print("[INFO] full level accepts partial coverage under --allow-partial; status is PARTIAL_EXPLICIT_NOT_FULL.")
        return 0
    _print("[FAIL] full level did not cover all input Origins; remove --max-origins or use representative.")
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-forecast",
        description="GPU demand forecasting customer software package (works offline after installation; does not start expensive computations by default)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show version, configuration, and SDK environment status")
    p_status.set_defaults(func=command_status)

    p_train = sub.add_parser("train", help="Train CRBM (prints only the plan by default)")
    p_train.add_argument("--data", help="OriginBundle NPZ")
    p_train.add_argument("--codec", help="DDA-H codec JSON/NPZ")
    p_train.add_argument("--init-model", help="Initial CRBM (.npz or frozen .pt)")
    p_train.add_argument("--orders", help="Frozen per-epoch orders.npz")
    p_train.add_argument("--model-out", default="results/generated/model.npz")
    p_train.add_argument("--backend", choices=("gibbs", "exact", "sa"), default="gibbs")
    p_train.add_argument("--gpu", default="A100-P00")
    p_train.add_argument("--sa-strategy", default="SA256_N32_VISIBLE_RB")
    p_train.add_argument("--k", type=int, default=5)
    p_train.add_argument("--lr", type=float, default=0.01)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--epochs", type=int, default=10)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--execute", action="store_true")
    p_train.add_argument("--allow-sdk", action="store_true")
    p_train.add_argument("--sa-ledger", help="Persistent per-call ledger directory for real SA")
    p_train.add_argument("--sa-budget-config",
                         help="Explicit SA budget contract JSON; uses the conservative default budget if omitted")
    p_train.add_argument("--sa-budget-category", choices=(
        "prediction", "training", "research_comparison", "diagnostic_recovery",
    ), default="training")
    p_train.add_argument("--sa-run-id", help="Ledger run identifier (auto-generated if omitted)")
    p_train.add_argument(
        "--sa-ledger-force-unknown", action="store_true",
        help="After manually confirming there is no active executor, allow closing an incomplete INTENT")
    p_train.add_argument("--full", action="store_true")
    p_train.add_argument("--i-understand-cost", action="store_true")
    p_train.set_defaults(func=command_train)

    p_pred = sub.add_parser("predict", help="Probabilistic prediction (prints only the plan by default)")
    p_pred.add_argument("--data", help="OriginBundle NPZ")
    p_pred.add_argument("--model", help="CRBM parameter NPZ or frozen .pt")
    p_pred.add_argument("--codec", help="DDA-H codec JSON/NPZ")
    p_pred.add_argument("--out", help="Output directory")
    p_pred.add_argument("--backend", choices=("gibbs", "sa", "exact"), default="gibbs")
    p_pred.add_argument("--gpu", default="A100-P00")
    p_pred.add_argument("--training-seed", type=int, default=42)
    p_pred.add_argument("--seed", type=int, default=42)
    p_pred.add_argument("--numerics", choices=("auto", "frozen_float32", "numpy_float64"),
                        default="auto")
    p_pred.add_argument("--max-origins", type=int, default=1)
    p_pred.add_argument("--execute", action="store_true")
    p_pred.add_argument("--allow-sdk", action="store_true")
    p_pred.add_argument("--sa-ledger", help="Persistent per-call ledger directory for real SA")
    p_pred.add_argument("--sa-budget-config",
                        help="Explicit SA budget contract JSON; uses the conservative default budget if omitted")
    p_pred.add_argument("--sa-budget-category", choices=(
        "prediction", "training", "research_comparison", "diagnostic_recovery",
    ), default="prediction")
    p_pred.add_argument("--sa-run-id", help="Ledger run identifier (auto-generated if omitted)")
    p_pred.add_argument(
        "--sa-ledger-force-unknown", action="store_true",
        help="After manually confirming there is no active executor, allow closing an incomplete INTENT")
    p_pred.set_defaults(func=command_predict)

    p_cal = sub.add_parser("calibrate", help="Fit the QAC marginal map (prints only the plan by default)")
    p_cal.add_argument("--input", help="PIT JSON containing f_less/jump")
    p_cal.add_argument("--out", default="results/generated/qac_map.json")
    p_cal.add_argument("--execute", action="store_true")
    p_cal.set_defaults(func=command_calibrate)

    p_fr = sub.add_parser("frozen-replay", help="Single-step/short-sequence source-anchored frozen training replay")
    p_fr.add_argument("--run-dir", required=True, help="Frozen training run directory (contains checkpoints/diagnostics)")
    p_fr.add_argument("--derived-dir", required=True, help="Frozen derived-asset directory (contains train_conds.npy)")
    p_fr.add_argument("--strategy", choices=("auto", "gibbs", "sa"), default="auto")
    p_fr.add_argument("--codec", help="Frozen codec NPZ (required for Gibbs replay)")
    p_fr.add_argument("--orders", help="Frozen per-epoch orders.npz (required for Gibbs replay)")
    p_fr.add_argument("--steps", type=int, default=10, help="Number of replay steps, at most 10")
    p_fr.add_argument("--out", default="results/generated/frozen_replay/REPLAY.json")
    p_fr.add_argument("--execute", action="store_true")
    p_fr.set_defaults(func=command_frozen_replay)

    p_ft = sub.add_parser("full-train", help="Full 950-step frozen scientific training entry point (prints only the plan by default)")
    p_ft.add_argument("--gpu", choices=("A10-P01", "A100-P00", "A800-P00",
                                        "GPU1-P00", "GPU2-P01", "H800-P00"),
                      default="A100-P00")
    p_ft.add_argument("--strategy", choices=("gibbs", "sa"), default="gibbs")
    p_ft.add_argument("--seed", type=int, choices=(42, 43), default=43)
    p_ft.add_argument("--assembly", help="Full-training asset assembly manifest JSON")
    p_ft.add_argument("--research-root", help="phase2 scientific asset root (read-only data, no source imports)")
    p_ft.add_argument("--out", help="Output directory (must be under results/generated)")
    p_ft.add_argument("--sa-provider", choices=("frozen", "mock", "real_sdk"), default="frozen")
    p_ft.add_argument("--anchor-mode", choices=("e00", "frozen_step0"), default="e00")
    p_ft.add_argument("--max-updates", type=int, help="Diagnostic slice step count (1..20, requires --diagnostic-slice)")
    p_ft.add_argument("--diagnostic-slice", action="store_true")
    p_ft.add_argument("--confirm-token", help="Formal/slice confirmation token")
    p_ft.add_argument("--torch-threads", type=int)
    p_ft.add_argument("--resume", dest="resume", action="store_true", default=True)
    p_ft.add_argument("--no-resume", dest="resume", action="store_false")
    p_ft.add_argument("--allow-real-sdk", action="store_true")
    p_ft.add_argument("--sa-ledger", help="Persistent per-call ledger directory for real SA")
    p_ft.add_argument("--sa-budget-config",
                      help="Explicit SA budget contract JSON; uses the conservative default budget if omitted")
    p_ft.add_argument("--sa-budget-category", choices=(
        "prediction", "training", "research_comparison", "diagnostic_recovery",
    ), default="training")
    p_ft.add_argument("--sa-run-id", help="Ledger run identifier (auto-generated if omitted)")
    p_ft.add_argument(
        "--sa-ledger-force-unknown", action="store_true",
        help="After manually confirming there is no active executor, allow closing an incomplete INTENT")
    p_ft.add_argument("--i-understand-full-cost", action="store_true")
    p_ft.add_argument("--execute", action="store_true")
    p_ft.set_defaults(func=command_full_train)

    p_eval = sub.add_parser("evaluate", help="Frozen table re-aggregation, manifest verification, and prediction rescoring")
    p_eval.add_argument("--results-root")
    p_eval.add_argument("--out")
    p_eval.add_argument("--predictions", help="Prediction directory containing a manifest and ORIGIN_*.npz")
    p_eval.add_argument("--labels", help="labels NPZ containing origins/y")
    p_eval.add_argument("--prediction-manifest", help="External prediction manifest (defaults to PREDICTION_RUN.json inside the directory)")
    p_eval.add_argument("--support", help="common-grid support .npy or NPZ containing support")
    p_eval.add_argument("--qac-maps", help="Frozen QAC map JSON")
    p_eval.add_argument("--high-threshold", type=float, help="joint/tail high-demand threshold")
    p_eval.add_argument("--allow-partial", action="store_true", help="Explicitly allow partial Origin coverage")
    p_eval.add_argument("--execute", action="store_true")
    p_eval.set_defaults(func=command_evaluate)

    p_rep = sub.add_parser("reproduce", help="Layered reproduction entry point (default aggregate)")
    p_rep.add_argument("--level", choices=("aggregate", "rescore", "representative", "full"),
                       default="aggregate")
    p_rep.add_argument("--results-root")
    p_rep.add_argument("--out")
    p_rep.add_argument("--data")
    p_rep.add_argument("--model")
    p_rep.add_argument("--codec")
    p_rep.add_argument("--backend", choices=("gibbs", "sa", "exact"), default="gibbs")
    p_rep.add_argument("--gpu", default="A100-P00")
    p_rep.add_argument("--training-seed", type=int, default=42)
    p_rep.add_argument("--seed", type=int, default=42)
    p_rep.add_argument("--numerics", choices=("auto", "frozen_float32", "numpy_float64"),
                       default="auto")
    p_rep.add_argument("--max-origins", type=int, default=0)
    p_rep.add_argument("--sa-ledger", help="Persistent per-call ledger directory for real SA")
    p_rep.add_argument("--sa-budget-config",
                       help="Explicit SA budget contract JSON; uses the conservative default budget if omitted")
    p_rep.add_argument("--sa-budget-category", choices=(
        "prediction", "training", "research_comparison", "diagnostic_recovery",
    ), default="prediction")
    p_rep.add_argument("--sa-run-id", help="Ledger run identifier (auto-generated if omitted)")
    p_rep.add_argument(
        "--sa-ledger-force-unknown", action="store_true",
        help="After manually confirming there is no active executor, allow closing an incomplete INTENT")
    p_rep.add_argument("--predictions", help="Prediction directory containing a manifest and ORIGIN_*.npz")
    p_rep.add_argument("--labels", help="labels NPZ containing origins/y")
    p_rep.add_argument("--prediction-manifest", help="External prediction manifest (defaults to PREDICTION_RUN.json inside the directory)")
    p_rep.add_argument("--support", help="common-grid support .npy or NPZ containing support")
    p_rep.add_argument("--qac-maps", help="Frozen QAC map JSON")
    p_rep.add_argument("--high-threshold", type=float, help="joint/tail high-demand threshold")
    p_rep.add_argument("--allow-partial", action="store_true", help="Explicitly allow partial Origin coverage")
    p_rep.add_argument("--execute", action="store_true")
    p_rep.add_argument("--allow-sdk", action="store_true")
    p_rep.add_argument("--i-understand-cost", action="store_true")
    p_rep.set_defaults(func=command_reproduce)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
