"""Full 950-step frozen scientific training entry point.

This module is strictly separated from the 1..10-step source-anchored replay in ``frozen_training.py``:

* Training protocol: 10 epochs x 95 steps = 950 updates, batch 32, SGD lr 0.01,
  Gibbs CD-5, SA256-N32 Visible-RB;
* Numerics: frozen PyTorch float32 state dictionary, frozen orders, frozen condition fields,
  and the distinction between genuine Gibbs and genuine SA negative phases; this module is not generic NumPy training;
* Full training is not "removing ``MAX_REPLAY_STEPS``": it independently implements the 950-step schedule,
  per-step latest checkpoint, milestone checkpoints, RNG/optimizer restoration, epoch boundaries, and
  diagnostic persistence;
* By default only the plan and cost are emitted and no updates are performed; formal 950-step training requires explicit confirmation.
* Real SA SDK calls are disabled by default; offline regression uses only frozen samples or the explicitly labeled
  ``MOCK_VISIBLE_RB_NOT_REAL_SA``, and must not be described as real SDK training.

This module only reads scientific asset paths registered in the assembly manifest (NPZ/PT/NPY/JSON); at runtime it does not
import internal research source code and does not add any internal source code to ``sys.path``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .frozen_training import (
    FrozenReplayError,
    FrozenTorchCRBM,
    PARAM_NAMES,
    build_optimizer,
    load_frozen_checkpoint,
)
from .training_protocol import (
    ASSEMBLY_SCHEMA,
    BATCH_SIZE,
    CHECKPOINT_SCHEMA,
    CHECKPOINT_STEPS,
    DEFAULT_SEED,
    DIAGNOSTIC_SLICE_TOKEN,
    DIAGNOSTIC_STEPS,
    DH,
    DV,
    EPOCHS,
    FROZEN_SAMPLE_CLASSIFICATION,
    FULL_RUN_TOKEN,
    FullTrainingError,
    GPUS,
    GPU_CONDITION_DIM,
    GPU_LABEL,
    GPU_WINDOW,
    K_CD,
    LR,
    MAX_DIAGNOSTIC_SLICE_UPDATES,
    MOCK_CLASSIFICATION,
    N_TRAIN,
    PARAM_ATTR,
    REAL_SDK_CLASSIFICATION,
    SA_CONFIG,
    SCHEMA,
    SEEDS,
    STEPS_PER_EPOCH,
    STRATEGY_LABEL,
    STRATEGY_SOURCE,
    UPDATES,
    asset_path,
    checkpoint_steps,
    find_asset,
    load_assembly,
    load_protocol,
    package_assembly_path,
    parse_training_protocol,
    resolve_research_root,
    step_schedule,
    verify_assembly,
)
from .encoding import codes_to_gray_bits, integers_to_bits
from .io import file_record, sha256_array, sha256_file, utcnow, write_json
from .seeds import sa_training_seed

# -----------------------------------------------------------------------------
# Training assets and identity
# -----------------------------------------------------------------------------
@dataclass
class TrainingBundle:
    gpu: str
    seed: int
    conditions: np.ndarray
    bits: np.ndarray
    orders: np.ndarray
    initial_checkpoint: dict
    initial_path: Path
    identity: dict


def _param_sha256_from_state(state: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode("utf-8"))
        h.update(np.ascontiguousarray(state[key].detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def _model_hash_from_state(state: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(np.ascontiguousarray(state[key].detach().cpu().numpy()).tobytes())
    return h.hexdigest()[:16]


def _bits_from_codec(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the 28 Gray bits used for training and distinguish physical-code binary from Gray bit order.

    In the authoritative GPU1 codebook, ``train_bits`` stores the BINARY expansion of
    physical state codes, not the Gray bits required for training. If ``train_codes`` exists,
    rebuild Gray bits from it and verify element by element; other GPUs use
    ``train_gray_bits`` directly. Any key with undeterminable semantics fails immediately, preventing training with the wrong bit order.
    """
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        codes = (
            np.asarray(z["train_codes"], dtype=np.int64)
            if "train_codes" in keys else None
        )
        if "train_gray_bits" in keys:
            key = "train_gray_bits"
            raw = np.asarray(z[key], dtype=np.float32)
            bits = raw
        elif "train_bits" in keys:
            key = "train_bits"
            raw = np.asarray(z[key], dtype=np.float32)
            if codes is None:
                raise FullTrainingError(
                    f"train_bits has no train_codes; cannot determine Gray/BINARY bit order: {path}"
                )
            gray = codes_to_gray_bits(codes)
            binary = integers_to_bits(codes).reshape(codes.shape[0], DV)
            if raw.shape == gray.shape and np.array_equal(raw, gray):
                bits = gray.astype(np.float32)
            elif raw.shape == binary.shape and np.array_equal(raw, binary):
                # Authoritative GPU1 layout: physical-code binary -> explicitly remapped to Gray.
                bits = gray.astype(np.float32)
            else:
                raise FullTrainingError(
                    f"train_bits is neither Gray nor a physical-code BINARY expansion: {path}"
                )
        elif "train_gray_integers" in keys:
            key = "train_gray_integers"
            g = np.asarray(z[key], dtype=np.int64)
            if g.ndim != 2:
                raise FullTrainingError(f"Unexpected Gray integer shape: {g.shape}")
            bits = integers_to_bits(g)
            raw = bits
        else:
            raise FullTrainingError(
                f"Codec asset is missing train_gray_bits/train_bits/train_gray_integers: {path}"
            )
        if bits.shape != (N_TRAIN, DV):
            raise FullTrainingError(f"Unexpected codec asset Gray bits shape: {bits.shape}")
        if not np.all(np.isin(bits, [0.0, 1.0])):
            raise FullTrainingError(f"Codec asset Gray bits are not binary: {path}")
        if codes is not None:
            if codes.shape != (N_TRAIN, 4):
                raise FullTrainingError(f"Unexpected codec asset train_codes shape: {codes.shape}")
            expected = codes_to_gray_bits(codes)
            if not np.array_equal(bits, expected):
                raise FullTrainingError(
                    f"Codec asset {key} does not match the Gray mapping of train_codes: {path}"
                )
        if "centres" in z.files:
            centres = np.asarray(z["centres"], dtype=np.int64)
        elif "centers" in z.files:
            centres = np.asarray(z["centers"], dtype=np.int64)
        else:
            raise FullTrainingError(f"Codec asset is missing centres/centers: {path}")
    return bits, centres


def _load_orders(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        keys = [f"epoch_{e}" for e in range(EPOCHS)]
        if not all(k in z.files for k in keys):
            raise FullTrainingError(f"orders is missing epoch_0..epoch_9: {path}")
        orders = np.stack([np.asarray(z[k], dtype=np.int64) for k in keys], axis=0)
    if orders.shape != (EPOCHS, N_TRAIN):
        raise FullTrainingError(f"orders shape {orders.shape} != {(EPOCHS, N_TRAIN)}")
    for e in range(EPOCHS):
        if not np.array_equal(np.sort(orders[e]), np.arange(N_TRAIN)):
            raise FullTrainingError(f"orders epoch {e} is not a complete permutation")
    return orders


def load_training_bundle(
    gpu: str,
    seed: int,
    assembly: dict,
    root: Path,
) -> TrainingBundle:
    if gpu not in GPUS:
        raise FullTrainingError(f"Unauthorized GPU: {gpu}")
    if int(seed) not in SEEDS:
        raise FullTrainingError(f"Unauthorized training seed: {seed}")

    e00_entry = find_asset(assembly, role="INITIAL_CHECKPOINT", gpu=gpu, seed=seed)
    cond_entry = find_asset(assembly, role="TRAIN_CONDITIONS", gpu=gpu)
    codec_entry = find_asset(assembly, role="CODEC", gpu=gpu)
    orders_entry = find_asset(assembly, role="ORDERS", gpu=gpu, seed=seed)
    e00_path = asset_path(e00_entry, root)
    cond_path = asset_path(cond_entry, root)
    codec_path = asset_path(codec_entry, root)
    orders_path = asset_path(orders_entry, root)

    conditions = np.asarray(np.load(cond_path, allow_pickle=False), dtype=np.float32)
    if conditions.shape != (N_TRAIN, GPU_CONDITION_DIM[gpu]):
        raise FullTrainingError(
            f"{gpu}: condition field shape {conditions.shape} != "
            f"{(N_TRAIN, GPU_CONDITION_DIM[gpu])}"
        )
    if not np.all(np.isfinite(conditions)):
        raise FullTrainingError(f"{gpu}: condition field contains non-finite values")

    bits, centres = _bits_from_codec(codec_path)
    if bits.shape != (N_TRAIN, DV):
        raise FullTrainingError(f"{gpu}: Gray bits shape {bits.shape}")
    if not np.all(np.isin(bits, [0.0, 1.0])):
        raise FullTrainingError(f"{gpu}: Gray bits are not binary")
    if centres.shape != (4, 128) or not np.all(np.diff(centres, axis=1) > 0):
        raise FullTrainingError(f"{gpu}: centres shape/monotonicity invalid {centres.shape}")
    orders = _load_orders(orders_path)

    state = load_frozen_checkpoint(e00_path)
    model_state = state["model_state"]
    if set(model_state) != set(PARAM_NAMES):
        raise FullTrainingError(f"{gpu}: initial state keys {sorted(model_state)}")
    if int(model_state["linear_bias"].numel()) != DV + DH:
        raise FullTrainingError(f"{gpu}: linear_bias is not 36-dimensional")
    if tuple(model_state["visible_condition_coef"].shape) != (DV, GPU_CONDITION_DIM[gpu]):
        raise FullTrainingError(f"{gpu}: U shape invalid")
    if tuple(model_state["hidden_condition_coef"].shape) != (DH, GPU_CONDITION_DIM[gpu]):
        raise FullTrainingError(f"{gpu}: V shape invalid")
    params_sha = _param_sha256_from_state(model_state)
    expected_params = (
        e00_entry.get("expected_params_sha256")
        or state.get("params_sha256")
    )
    if params_sha != expected_params:
        raise FullTrainingError(
            f"{gpu}/S{seed}: initial parameter SHA {params_sha} != {expected_params}"
        )
    if int(state.get("seed", seed)) != int(seed):
        raise FullTrainingError(f"{gpu}/S{seed}: E00 seed mismatch")
    if int(state.get("W", GPU_WINDOW[gpu])) != GPU_WINDOW[gpu]:
        raise FullTrainingError(f"{gpu}: E00 W geometry mismatch")
    if int(state.get("Dl", GPU_CONDITION_DIM[gpu])) != GPU_CONDITION_DIM[gpu]:
        raise FullTrainingError(f"{gpu}: E00 Dl geometry mismatch")

    bits_sha = sha256_array(bits)
    centres_sha = sha256_array(centres)
    orders_sha = sha256_array(orders)
    identity = {
        "schema": SCHEMA,
        "gpu": gpu,
        "seed": int(seed),
        "protocol_sha256": assembly.get("protocol", {}).get("sha256"),
        "train_conds_file_sha256": sha256_file(cond_path),
        "train_conds_array_sha256": sha256_array(conditions),
        "train_gray_bits_sha256": bits_sha,
        "centres_sha256": centres_sha,
        "orders_file_sha256": sha256_file(orders_path),
        "orders_content_sha256": orders_sha,
        "e00_file_sha256": sha256_file(e00_path),
        "e00_params_sha256": params_sha,
        "e00_seed": int(seed),
    }

    # Compare each field against the frozen protocol registry; any drift fails immediately.
    key = f"{gpu}|S{int(seed)}"
    td = (assembly.get("protocol_expected") or {}).get(key)
    if td:
        checks = {
            "train_conds_file_sha256": td.get("train_conds_sha256"),
            "train_gray_bits_sha256": td.get("train_gray_bits_sha256"),
            "centres_sha256": td.get("centres_sha256"),
            "orders_file_sha256": td.get("orders_file_sha256"),
            "orders_content_sha256": td.get("orders_content_sha256"),
            "e00_params_sha256": td.get("e00_params_sha256"),
        }
        for name, expected in checks.items():
            if expected and identity[name] != expected:
                raise FullTrainingError(
                    f"{gpu}/S{seed}: {name} {identity[name]} != protocol {expected}"
                )

    return TrainingBundle(
        gpu=gpu,
        seed=int(seed),
        conditions=conditions,
        bits=bits,
        orders=orders,
        initial_checkpoint=state,
        initial_path=e00_path,
        identity=identity,
    )


# -----------------------------------------------------------------------------
# Frozen single-step math (field-for-field identical to the authoritative source)
# -----------------------------------------------------------------------------
def _torch():
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise FullTrainingError("Full training requires torch>=2.0") from exc
    return torch


def positive_stats(model: FrozenTorchCRBM, v_data, condition) -> dict:
    torch = model.torch
    b_eff = model.effective_hidden(condition)
    r = torch.sigmoid(v_data @ model.W + b_eff)
    b = v_data.shape[0]
    return {
        "v_mean": v_data.mean(dim=0).detach(),
        "r_mean": r.mean(dim=0).detach(),
        "M_vh": (v_data.t() @ r / b).detach(),
        "U_stat": (v_data.t() @ condition / b).detach(),
        "V_stat": (r.t() @ condition / b).detach(),
    }


def negative_stats_from_samples(model: FrozenTorchCRBM, samples, condition) -> dict:
    """SA Visible-RB negative phase: average the 32 samples per condition first, then average over the batch."""
    torch = model.torch
    b, s, dv = samples.shape
    if dv != DV:
        raise FullTrainingError(f"SA sample visible dimension {dv} != {DV}")
    b_eff = model.effective_hidden(condition)
    r_s = torch.sigmoid(samples @ model.W + b_eff.unsqueeze(1))
    mu_v_cond = samples.mean(dim=1)
    mu_h_cond = r_s.mean(dim=1)
    m_cond = torch.einsum("bsi,bsj->bij", samples, r_s) / float(s)
    return {
        "mu_v": mu_v_cond.mean(dim=0).detach(),
        "mu_h": mu_h_cond.mean(dim=0).detach(),
        "M_vh": m_cond.mean(dim=0).detach(),
        "U_stat": (mu_v_cond.t() @ condition / float(b)).detach(),
        "V_stat": (mu_h_cond.t() @ condition / float(b)).detach(),
        "mu_v_cond": mu_v_cond.detach(),
        "mu_h_cond": mu_h_cond.detach(),
    }


def assemble_grads(pos: dict, neg: dict) -> dict:
    torch = _torch()
    return {
        "quadratic_coef": (neg["M_vh"] - pos["M_vh"]).detach(),
        "linear_bias": torch.cat([
            (neg["mu_v"] - pos["v_mean"]).detach(),
            (neg["mu_h"] - pos["r_mean"]).detach(),
        ]).detach(),
        "visible_condition_coef": (neg["U_stat"] - pos["U_stat"]).detach(),
        "hidden_condition_coef": (neg["V_stat"] - pos["V_stat"]).detach(),
    }


def _set_grads(model: FrozenTorchCRBM, grads: dict) -> float:
    total = 0.0
    with model.torch.no_grad():
        for name in PARAM_NAMES:
            attr = PARAM_ATTR[name]
            g = grads[name].detach().to(dtype=getattr(model, attr).dtype)
            getattr(model, attr).grad = g.clone()
            total += float(g.to(model.torch.float64).pow(2).sum().item())
    return math.sqrt(total)


# -----------------------------------------------------------------------------
# SA negative-phase providers: frozen samples / explicit mock / real Kaiwu
# -----------------------------------------------------------------------------
def build_ising(a_eff: np.ndarray, b_eff: np.ndarray, w: np.ndarray) -> np.ndarray:
    a = np.asarray(a_eff, dtype=np.float64)
    b = np.asarray(b_eff, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if a.shape != (DV,) or b.shape != (DH,) or w.shape != (DV, DH):
        raise FullTrainingError("Unexpected Ising field/weight shape")
    n = DV + DH
    j = np.zeros((n + 1, n + 1), dtype=np.float64)
    j[:DV, DV:-1] = w / 8.0
    j[DV:-1, :DV] = w.T / 8.0
    cs = np.zeros(n, dtype=np.float64)
    cs[:DV] = w.sum(axis=1) / 8.0
    cs[DV:] = w.sum(axis=0) / 8.0
    ib = np.concatenate([a, b]) / 4.0 + cs
    j[:n, -1] = ib
    j[-1, :n] = ib
    return j


def decode_spins(spins: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out = np.asarray(spins, dtype=np.float64)
    if out.ndim != 2 or out.shape[1] != SA_CONFIG["n_spins"]:
        raise FullTrainingError(f"Unexpected SA spin output shape {out.shape}")
    if not np.all(np.isin(out, [-1, 1])):
        raise FullTrainingError("SA output is not ±1 spins")
    v = ((out[:, :DV] + 1) // 2).astype(np.int8)
    h = ((out[:, DV:DV + DH] + 1) // 2).astype(np.int8)
    aux = out[:, -1].astype(np.int8)
    if not np.all(aux == 1):
        raise FullTrainingError("SA auxiliary spin is not fixed at +1")
    if not np.all(np.isin(v, [0, 1])):
        raise FullTrainingError("SA visible bit decoding failed")
    return v, h, aux


def _mock_sa_samples(model: FrozenTorchCRBM, v_data, condition,
                     *, step: int, gpu: str, seed: int) -> dict:
    """Deterministic mock Visible-RB samples; explicitly labeled, not real SDK training."""
    torch = model.torch
    a_eff = model.effective_visible(condition)
    b_eff = model.effective_hidden(condition)
    b = v_data.shape[0]
    s = SA_CONFIG["samples_per_condition"]
    v_all = torch.empty((b, s, DV), dtype=torch.float32)
    h_all = torch.empty((b, s, DH), dtype=torch.float32)
    for i in range(b):
        text = f"MOCK_SA_VISIBLE_RB|{gpu}|{int(seed)}|{int(step)}|{i}"
        local_seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
        local_seed = local_seed % (2 ** 63 - 1)
        g = torch.Generator(device="cpu")
        g.manual_seed(local_seed)
        v = (torch.rand((s, DV), generator=g) <
             torch.sigmoid(a_eff[i]).unsqueeze(0)).float()
        h = torch.zeros((s, DH), dtype=torch.float32)
        for _ in range(6):
            h_prob = torch.sigmoid(v @ model.W + b_eff[i])
            h = (h_prob > torch.rand((s, DH), generator=g)).float()
            v_prob = torch.sigmoid(h @ model.W.t() + a_eff[i])
            v = (v_prob > torch.rand((s, DV), generator=g)).float()
        v_all[i] = v
        h_all[i] = h
    return {
        "v_samples": v_all,
        "h_samples": h_all,
        "provider": "mock",
        "classification": MOCK_CLASSIFICATION,
        "sdk_calls": 0,
        "returned_samples": 0,
        "wall_seconds": 0.0,
        "note": "Deterministic mock input; only validates the training loop and must not be described as real SA training.",
    }


def _frozen_sa_samples(assembly: dict, root: Path, *, gpu: str, seed: int,
                       step: int, indices: np.ndarray, v_data: np.ndarray,
                       theta_before: np.ndarray) -> dict:
    entry = find_asset(
        assembly, role="REGRESSION_DIAGNOSTIC",
        gpu=gpu, seed=seed, strategy="sa", step=step,
    )
    path = asset_path(entry, root)
    with np.load(path, allow_pickle=False) as z:
        if "v_samples" not in z.files:
            raise FullTrainingError(f"Frozen diagnostic is missing v_samples: {path}")
        samples = np.asarray(z["v_samples"], dtype=np.float32)
        h_samples = np.asarray(z["h_samples"], dtype=np.int8) \
            if "h_samples" in z.files else np.zeros((samples.shape[0], samples.shape[1], DH), dtype=np.int8)
        ref_indices = np.asarray(z["indices"], dtype=np.int64)
        ref_v = np.asarray(z["v_data"], dtype=np.float32)
        ref_theta = np.asarray(z["theta_before"], dtype=np.float64)
    if not np.array_equal(indices, ref_indices):
        raise FullTrainingError("Frozen SA diagnostic indices do not match the current batch")
    if not np.array_equal(np.asarray(v_data, dtype=np.float32), ref_v):
        raise FullTrainingError("Frozen SA diagnostic v_data does not match the current batch")
    max_theta = float(np.max(np.abs(theta_before - ref_theta))) if theta_before.size else 0.0
    if max_theta > 1e-9:
        raise FullTrainingError(
            f"Frozen SA diagnostic theta_before does not match the current model: max_abs={max_theta:.3e}; "
            "frozen samples may only be used with their registered model state"
        )
    return {
        "v_samples": _torch().as_tensor(samples, dtype=_torch().float32),
        "h_samples": _torch().as_tensor(h_samples, dtype=_torch().float32),
        "provider": "frozen",
        "classification": FROZEN_SAMPLE_CLASSIFICATION,
        "sdk_calls": 0,
        "returned_samples": 0,
        "wall_seconds": 0.0,
        "note": "Registered 32x32 visible samples from the frozen diagnostic; offline analytical replay, not a real SDK call.",
        "reference_npz": entry["source_relative_path"],
    }


def _real_sdk_samples(model: FrozenTorchCRBM, v_data, condition,
                      *, step: int, gpu: str, seed: int,
                      ledger=None, ledger_category: str = "training",
                      ledger_run_id: str | None = None) -> dict:
    """Real Kaiwu 1.4.4 SA negative phase for training; the default path never reaches this.

    Every real solve is registered in the persistent ledger before the sampler is constructed; failures,
    invalid outputs, and reruns after recovery all count against the budget. The ledger does not change SA parameters or seeds.
    """
    from .samplers.kaiwu_sa import KaiwuSDKBackend, SAConfig, SAError

    torch = model.torch
    w = model.W.detach().cpu().numpy().astype(np.float64)
    a = model.visible_bias.detach().cpu().numpy().astype(np.float64)
    b = model.hidden_bias.detach().cpu().numpy().astype(np.float64)
    # FrozenTorchCRBM stores condition coefficients as U/V; only
    # state_arrays() uses the scientific visible_condition_coef / hidden_condition_coef names.
    u = model.U.detach().cpu().numpy().astype(np.float64)
    v_mat = model.V.detach().cpu().numpy().astype(np.float64)
    c_np = condition.detach().cpu().numpy().astype(np.float64)
    a_eff = a[None, :] + c_np @ u.T
    b_eff = b[None, :] + c_np @ v_mat.T
    cfg = SAConfig(
        initial_temperature=SA_CONFIG["initial_temperature"],
        alpha=SA_CONFIG["alpha"],
        cutoff_temperature=SA_CONFIG["cutoff_temperature"],
        iterations_per_t=SA_CONFIG["iterations_per_t"],
        size_limit=SA_CONFIG["size_limit"],
        process_num=SA_CONFIG["process_num"],
        samples_per_call=SA_CONFIG["samples_per_condition"],
        samples_per_condition=SA_CONFIG["samples_per_condition"],
        calls_per_condition=SA_CONFIG["calls_per_condition"],
        purpose="training",
    )
    cfg.validate()
    if ledger is None:
        raise FullTrainingError(
            "Real SA training requires a persistent ledger; unregistered calls must not be issued"
        )
    if not ledger_run_id:
        raise FullTrainingError("Real SA training ledger is missing run_id")
    try:
        backend = KaiwuSDKBackend(
            cfg, expected_version="1.4.4", ledger=ledger,
            ledger_category=ledger_category, ledger_run_id=ledger_run_id,
        )
    except Exception as exc:  # noqa: BLE001
        raise FullTrainingError(f"Real Kaiwu backend unavailable: {exc}") from exc
    bsz = v_data.shape[0]
    s = SA_CONFIG["samples_per_condition"]
    v_all = np.empty((bsz, s, DV), dtype=np.float32)
    h_all = np.empty((bsz, s, DH), dtype=np.int8)
    j_hashes = []
    wall = 0.0
    for i in range(bsz):
        j = build_ising(a_eff[i], b_eff[i], w)
        j_hashes.append(sha256_array(j))
        s_seed = sa_training_seed(
            gpu, STRATEGY_SOURCE["sa"], int(seed), int(step), int(i)
        )
        t0 = time.monotonic()
        spins = backend.solve(
            j, seed=int(s_seed), call_index=int(i),
            context={
                "purpose": "CLIENT_REAL_SA_TRAINING",
                "gpu": gpu, "step": int(step), "condition_index": int(i),
                "training_seed": int(seed),
                "strategy": STRATEGY_SOURCE["sa"],
                "J_sha256": sha256_array(j),
            },
        )
        wall += time.monotonic() - t0
        vb, hb, _ = decode_spins(spins)
        v_all[i] = vb.astype(np.float32)
        h_all[i] = hb
    return {
        "v_samples": torch.as_tensor(v_all, dtype=torch.float32),
        "h_samples": torch.as_tensor(h_all, dtype=torch.float32),
        "provider": "real_sdk",
        "classification": REAL_SDK_CLASSIFICATION,
        "sdk_calls": int(backend.calls),
        "returned_samples": int(backend.samples),
        "sdk_failures": int(backend.failures),
        "sdk_origin": getattr(backend, "sdk_module_origin", None),
        "wall_seconds": float(wall),
        "j_hashes_sha256": sha256_array(np.asarray(
            [int(x[:16], 16) for x in j_hashes], dtype=np.uint64
        )),
        "note": "Real Kaiwu 1.4.4 call; reachable only with explicit --allow-real-sdk.",
    }


# -----------------------------------------------------------------------------
# Planning and execution
# -----------------------------------------------------------------------------
def _run_id(gpu: str, strategy: str, seed: int,
            max_updates: int | None = None) -> str:
    base = f"GDF_{GPU_LABEL[gpu]}_{STRATEGY_LABEL[strategy]}_S{int(seed):02d}"
    if max_updates is not None:
        return f"{base}_DIAG{int(max_updates)}"
    return base


def default_output_dir(gpu: str, strategy: str, seed: int) -> Path:
    from .config import results_root

    return (
        results_root() / "generated" / "full_training"
        / f"S{int(seed):02d}" / STRATEGY_LABEL[strategy] / GPU_LABEL[gpu]
    )


def plan_full_training(
    *,
    gpu: str,
    strategy: str,
    seed: int = DEFAULT_SEED,
    output_dir=None,
    sa_provider: str = "frozen",
) -> dict:
    if gpu not in GPUS:
        raise FullTrainingError(f"Unauthorized GPU: {gpu}")
    if strategy not in STRATEGY_LABEL:
        raise FullTrainingError(f"Unauthorized strategy: {strategy}")
    if int(seed) not in SEEDS:
        raise FullTrainingError(f"Unauthorized seed: {seed}")
    if sa_provider not in ("frozen", "mock", "real_sdk"):
        raise FullTrainingError(f"Unknown SA provider: {sa_provider}")
    out = Path(output_dir) if output_dir is not None else default_output_dir(
        gpu, strategy, seed
    )
    sdk_calls = (
        UPDATES * BATCH_SIZE
        if strategy == "sa" and sa_provider == "real_sdk" else 0
    )
    samples = (
        UPDATES * BATCH_SIZE * SA_CONFIG["samples_per_condition"]
        if strategy == "sa" and sa_provider == "real_sdk" else 0
    )
    return {
        "schema": SCHEMA,
        "mode": "PLAN_ONLY",
        "run_id": _run_id(gpu, strategy, seed),
        "gpu": gpu,
        "seed": int(seed),
        "strategy": strategy,
        "strategy_source": STRATEGY_SOURCE[strategy],
        "output_dir": str(out),
        "full_training": {
            "updates": UPDATES,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "steps_per_epoch": STEPS_PER_EPOCH,
            "optimizer": "SGD",
            "lr": LR,
            "k_cd": K_CD,
            "numerics": "TORCH_FLOAT32_FROZEN_STATE_DICT",
            "checkpoint_steps": checkpoint_steps(),
            "diagnostic_steps": DIAGNOSTIC_STEPS,
        },
        "sa": {
            "provider": sa_provider if strategy == "sa" else None,
            "provider_classification": (
                FROZEN_SAMPLE_CLASSIFICATION if sa_provider == "frozen"
                else MOCK_CLASSIFICATION if sa_provider == "mock"
                else REAL_SDK_CLASSIFICATION
            ) if strategy == "sa" else "NOT_APPLICABLE_GIBBS",
            "planned_sdk_calls": int(sdk_calls),
            "planned_returned_samples": int(samples),
            "config": dict(SA_CONFIG),
        },
        "cost": {
            "updates": UPDATES,
            "parameter_updates": UPDATES,
            "batch_examples_per_update": BATCH_SIZE,
            "planned_sdk_calls": int(sdk_calls),
            "planned_returned_samples": int(samples),
            "actual_sdk_calls_this_release": 0,
            "formal_training_executed": False,
        },
        "execute_requires": {
            "flag": "--execute",
            "confirmation_token": FULL_RUN_TOKEN,
            "full_cost_flag": "--i-understand-full-cost",
            "sa_real_sdk_flag": "--allow-real-sdk" if strategy == "sa" else None,
        },
        "note": (
            "By default only the plan is printed. Formal 950-step training requires explicit confirmation of scope and cost; "
            "this plan neither executes formal training nor issues real SA calls."
        ),
    }


def _atomic_torch_save(payload: dict, path: Path) -> None:
    torch = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    with open(tmp, "rb+") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _append_csv(path: Path, fields: tuple[str, ...], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
        fh.flush()
        os.fsync(fh.fileno())


STEP_FIELDS = (
    "run_id", "gpu", "strategy", "seed", "epoch", "batch", "step", "batch_size",
    "theta_before_sha256", "theta_after_sha256", "train_loss", "grad_norm",
    "update_norm", "provider", "provider_classification",
    "sdk_calls_step", "sdk_samples_step", "finite", "diagnostic_saved",
    "origin_first", "origin_last", "wall_seconds",
)


def _checkpoint_payload(
    *, run_id: str, gpu: str, strategy: str, seed: int, step: int,
    epoch: int, batch: int, model: FrozenTorchCRBM, opt, identity: dict,
    provider: str, provider_classification: str,
    sdk_calls: int, sdk_samples: int, sdk_failures: int,
    sampling_seconds: float, compute_seconds: float,
    cumulative_wall: float, last_row: dict | None,
    completed: bool = False,
) -> dict:
    torch = _torch()
    state = model.state_arrays()
    model_state = {
        k: torch.as_tensor(v, dtype=torch.float32).clone() for k, v in state.items()
    }
    return {
        "schema": CHECKPOINT_SCHEMA,
        "software_version": __version__,
        "run_id": run_id,
        "gpu": gpu,
        "strategy": strategy,
        "seed": int(seed),
        "step": int(step),
        "epoch": int(epoch),
        "batch": int(batch),
        "completed": bool(completed),
        "identity": identity,
        "provider": provider,
        "provider_classification": provider_classification,
        "model_state": model_state,
        "optimizer_state": opt.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "sdk_calls": int(sdk_calls),
        "sdk_samples": int(sdk_samples),
        "sdk_failures": int(sdk_failures),
        "sampling_seconds": float(sampling_seconds),
        "compute_seconds": float(compute_seconds),
        "cumulative_wall_seconds": float(cumulative_wall),
        "last_row": last_row,
        "param_sha256": _param_sha256_from_state(model_state),
        "model_hash": _model_hash_from_state(model_state),
    }


def _save_checkpoint(payload: dict, run_dir: Path, step: int) -> dict:
    ckpt_dir = run_dir / "checkpoints"
    latest = ckpt_dir / "latest.pt"
    _atomic_torch_save(payload, latest)
    saved = {"latest": str(latest), "latest_sha256": sha256_file(latest)}
    if int(step) in set(CHECKPOINT_STEPS):
        p = ckpt_dir / f"STEP_{int(step):04d}.pt"
        _atomic_torch_save(payload, p)
        saved[f"step_{int(step):04d}"] = str(p)
        saved[f"step_{int(step):04d}_sha256"] = sha256_file(p)
    return saved


def _load_latest(run_dir: Path) -> dict | None:
    p = run_dir / "checkpoints" / "latest.pt"
    if not p.is_file():
        return None
    return _torch().load(p, map_location="cpu", weights_only=False)


def _save_diagnostic(run_dir: Path, *, step: int, epoch: int, batch: int,
                     indices: np.ndarray, v_data, condition,
                     theta_before: np.ndarray, theta_after: np.ndarray,
                     delta: np.ndarray, pos: dict, neg: dict,
                     grads: dict, provider: str,
                     classification: str, extra: dict | None = None) -> dict:
    torch = _torch()
    ddir = run_dir / "diagnostics"
    ddir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": np.int64(step),
        "epoch": np.int64(epoch),
        "batch": np.int64(batch),
        "indices": np.asarray(indices, dtype=np.int64),
        "v_data": np.asarray(v_data.detach().cpu().numpy(), dtype=np.float32),
        "theta_before": np.asarray(theta_before, dtype=np.float64),
        "theta_after": np.asarray(theta_after, dtype=np.float64),
        "delta": np.asarray(delta, dtype=np.float64),
        "provider": np.asarray(provider),
        "provider_classification": np.asarray(classification),
    }
    for name in ("v_mean", "r_mean", "M_vh", "U_stat", "V_stat"):
        payload[f"pos_{name}"] = np.asarray(
            pos[name].detach().cpu().numpy(), dtype=np.float64
        )
    for name in ("mu_v", "mu_h", "M_vh", "U_stat", "V_stat"):
        payload[f"neg_strategy_{name}"] = np.asarray(
            neg[name].detach().cpu().numpy(), dtype=np.float64
        )
    for name in PARAM_NAMES:
        payload[f"grad_strategy_{name}"] = np.asarray(
            grads[name].detach().cpu().numpy(), dtype=np.float64
        )
    if extra:
        for k, val in extra.items():
            if isinstance(val, np.ndarray):
                payload[k] = val
            elif hasattr(val, "detach"):
                payload[k] = np.asarray(val.detach().cpu().numpy())
    path = ddir / f"STEP_{int(step):04d}.npz"
    tmp = ddir / f".STEP_{int(step):04d}.tmp.npz"
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)
    return file_record(path)


def _base_identity(bundle: TrainingBundle, provider: str,
                   classification: str, protocol_sha: str) -> dict:
    identity = dict(bundle.identity)
    identity["protocol_sha256"] = protocol_sha
    identity["provider"] = provider if provider else "NOT_SDK_GIBBS"
    identity["provider_classification"] = classification
    identity["sampling"] = (
        "SA256_N32_VISIBLE_RB" if provider in ("frozen", "mock", "real_sdk") else "GIBBS_CD5"
    )
    return identity


def _training_request_identity(
    *,
    gpu: str,
    strategy: str,
    seed: int,
    provider: str,
    provider_classification: str,
    data_identity: dict,
    protocol_sha256: str,
    anchor_mode: str,
    max_updates: int | None,
    software_version: str,
    torch_version: str,
) -> dict:
    """Full identity required for COMPLETE_ALREADY reuse.

    An existing completed result may be reused only when GPU, seed, strategy, model/data
    identity, training configuration, provider, software version, anchor mode, and run
    scope all match. A diagnostic slice and formal 950-step training are different run_kinds and are never reused interchangeably.
    """
    # ``max_updates`` is "the number of steps appended by this invocation", not
    # part of the run identity: an interrupted diagnostic may resume with a different appended step count; run_kind distinguishes diagnostic from formal training.
    return {
        "run_kind": "DIAGNOSTIC_SLICE" if max_updates is not None else "FORMAL_950",
        "diagnostic_slice": max_updates is not None,
        "gpu": gpu,
        "strategy": strategy,
        "seed": int(seed),
        "provider": provider,
        "provider_classification": provider_classification,
        "anchor_mode": anchor_mode,
        "software_version": software_version,
        "torch_version": torch_version,
        "protocol_sha256": protocol_sha256,
        "data_identity": data_identity,
        "training_config": {
            "updates": UPDATES,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "steps_per_epoch": STEPS_PER_EPOCH,
            "optimizer": "SGD",
            "lr": LR,
            "k_cd": K_CD,
            "numerics": "TORCH_FLOAT32_FROZEN_STATE_DICT",
            "sa_config": dict(SA_CONFIG) if strategy == "sa" else None,
        },
    }


def _check_existing_manifest(
    *,
    manifest_path: Path,
    request: dict,
    run_dir: Path,
    bundle: TrainingBundle | None = None,
) -> dict | None:
    """Return a reusable COMPLETE_ALREADY result; fail explicitly on any mismatch."""
    if not manifest_path.is_file():
        return None
    rec = json.loads(manifest_path.read_text(encoding="utf-8"))
    status = rec.get("status")
    if status not in ("COMPLETE", "PARTIAL_DIAGNOSTIC_SLICE"):
        raise FullTrainingError(f"Existing run_manifest status {status!r} is not reusable")
    rec_request = rec.get("request_identity")
    if not isinstance(rec_request, dict):
        raise FullTrainingError(
            "Existing run_manifest is missing request_identity; completed results "
            "without a request identity are not reused automatically"
        )
    if rec_request != request:
        keys = sorted(
            k for k in set(rec_request) | set(request)
            if rec_request.get(k) != request.get(k)
        )
        raise FullTrainingError(
            f"Existing run_manifest identity does not match the current request (fields: {keys}); "
            "refusing COMPLETE_ALREADY reuse"
        )
    expected_status = (
        "COMPLETE" if request["run_kind"] == "FORMAL_950"
        else "PARTIAL_DIAGNOSTIC_SLICE"
    )
    if status != expected_status:
        raise FullTrainingError(
            f"Existing run_manifest status {status} does not match request {expected_status}; "
            "diagnostic slices and formal training must use different output directories"
        )
    latest = run_dir / "checkpoints" / "latest.pt"
    if not latest.is_file():
        raise FullTrainingError("Existing run_manifest found but latest.pt is missing; refusing reuse")
    payload = _torch().load(latest, map_location="cpu", weights_only=False)
    formal = request["run_kind"] == "FORMAL_950"
    for key, expected in (
        ("run_id", rec.get("run_id")),
        ("gpu", request["gpu"]),
        ("strategy", request["strategy"]),
        ("seed", int(request["seed"])),
        ("provider", rec.get("provider")),
    ):
        if payload.get(key) != expected:
            raise FullTrainingError(
                f"latest.pt field {key} {payload.get(key)!r} != manifest {expected!r}"
            )
    if payload.get("identity") != request["data_identity"]:
        raise FullTrainingError("latest.pt data/sampling identity does not match manifest")
    if rec.get("software_version") != request["software_version"]:
        raise FullTrainingError(
            f"manifest software version {rec.get('software_version')!r} != "
            f"{request['software_version']!r}"
        )
    param_sha = payload.get("param_sha256")
    payload_step = int(payload.get("step", -1))
    manifest_step = int(rec.get("step", -1))
    if not formal:
        # The diagnostic manifest is only a progress record and may lag behind a
        # later latest.pt after an interruption. Resume is allowed when identity matches and progress has not moved backwards; it is never treated as complete.
        if payload_step < manifest_step:
            raise FullTrainingError(
                f"latest.pt step {payload_step} is behind diagnostic manifest "
                f"{manifest_step}; refusing backwards resume"
            )
        if payload_step == manifest_step and (
            not param_sha or param_sha != rec.get("params_sha256")
        ):
            raise FullTrainingError("latest.pt parameter SHA does not match diagnostic manifest")
        return None
    actual_sha = sha256_file(latest)
    expected_sha = rec.get("checkpoint_final_sha256")
    if not expected_sha or actual_sha != expected_sha:
        raise FullTrainingError(
            "Existing run_manifest checkpoint_final_sha256 does not match latest.pt; "
            "refusing reuse"
        )
    if payload_step != manifest_step:
        raise FullTrainingError(
            f"latest.pt step {payload_step} != manifest {manifest_step}"
        )
    if not param_sha or param_sha != rec.get("params_sha256"):
        raise FullTrainingError("latest.pt parameter SHA does not match manifest")
    if bundle is None:
        raise FullTrainingError(
            "COMPLETE_ALREADY integrity verification is missing the training assembly; refusing reuse"
        )
    if int(payload.get("step", -1)) != UPDATES or not bool(payload.get("completed")):
        raise FullTrainingError(
            "Existing run_manifest found but final checkpoint is not a completed 950-step run; refusing reuse"
        )
    audit = _audit_training_completion(
        run_dir=run_dir,
        latest=payload,
        bundle=bundle,
        request=request,
        identity=request["data_identity"],
        provider=str(request["provider"]),
        provider_classification=str(request["provider_classification"]),
        initial_params_sha=str(bundle.identity["e00_params_sha256"]),
        manifest=rec,
    )
    if not audit.get("all_pass"):
        raise FullTrainingError(
            "COMPLETE_ALREADY integrity verification failed: "
            + "; ".join(audit.get("problems", [])[:8])
        )
    return {
        "schema": SCHEMA,
        "status": "COMPLETE_ALREADY",
        "run_id": rec.get("run_id"),
        "output_dir": str(run_dir),
        "manifest": rec,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "formal_training_executed": bool(formal),
        "formal_training_started": bool(formal),
        "formal_training_completed": bool(formal),
        "formal_scientific_training": bool(formal),
        "diagnostic_slice": not formal,
        "diagnostic_training_executed": not formal,
        "classification": (
            "FORMAL_FULL_TRAINING_COMPLETE" if formal
            else "DIAGNOSTIC_SLICE_NOT_FORMAL_TRAINING"
        ),
        "reused_existing_completion": True,
    }


# -----------------------------------------------------------------------------
# Training step/checkpoint/epoch-summary consistency and traceable recovery
# -----------------------------------------------------------------------------
TRAINING_RECOVERY_FILE = "TRAINING_RECOVERY.jsonl"
STEP_CSV_HEADER = STEP_FIELDS


class TrainingEvidenceError(FullTrainingError):
    """Training evidence is incomplete or cannot be uniquely recovered."""


def _append_training_recovery(run_dir: Path, action: str, **fields) -> dict:
    record = {
        "schema": "GPU_FORECASTING_TRAINING_RECOVERY_V1",
        "software_version": __version__,
        "action": str(action),
        "timestamp_utc": utcnow(),
        **_jsonable_training(fields),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / TRAINING_RECOVERY_FILE
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return record


def _jsonable_training(value):
    if isinstance(value, dict):
        return {str(k): _jsonable_training(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_training(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def _csv_scalar_equal(csv_text: str, expected) -> bool:
    """Compare CSV text with checkpoint/in-memory values; floats are compared exactly via Python repr round-trip."""
    try:
        if isinstance(expected, bool):
            if csv_text not in ("True", "False"):
                return False
            return (csv_text == "True") == bool(expected)
        if isinstance(expected, int):
            return int(csv_text) == int(expected)
        if isinstance(expected, float):
            return float(csv_text) == float(expected)
        if expected is None:
            return csv_text in ("", "None")
        return str(csv_text) == str(expected)
    except (TypeError, ValueError):
        return False


def _row_matches_checkpoint(row: dict, expected: dict) -> bool:
    if not isinstance(expected, dict):
        return False
    for field in STEP_FIELDS:
        if field not in expected:
            return False
        if not _csv_scalar_equal(str(row.get(field, "")), expected[field]):
            return False
    return True


def _read_steps_csv(
    path: Path,
    *,
    allow_partial_tail: bool,
    preserve_evidence: bool = False,
) -> tuple[list[dict], dict | None]:
    """Read steps.csv; allow only a single partially written tail record and preserve the original evidence first."""
    if not path.is_file():
        return [], None
    raw = path.read_bytes()
    if not raw.strip():
        return [], None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TrainingEvidenceError(f"steps.csv is not valid UTF-8: {exc}") from exc
    physical = text.splitlines()
    if not physical:
        return [], None
    parsed = list(csv.reader(physical))
    header = parsed[0] if parsed else []
    if header != list(STEP_CSV_HEADER):
        raise TrainingEvidenceError(
            f"steps.csv header does not match frozen STEP_FIELDS: {header[:6]}..."
        )
    data = parsed[1:]
    complete_texts: list[list[str]] = []
    tail_bad = not raw.endswith(b"\n")
    if tail_bad:
        # If the final newline is missing, the last line is always treated as incomplete and later rebuilt uniquely from the checkpoint.
        data = data[:-1] if data else data
    for idx, entry in enumerate(data, 1):
        if len(entry) != len(STEP_CSV_HEADER):
            if idx == len(data):
                tail_bad = True
                break
            raise TrainingEvidenceError(
                f"steps.csv row {idx + 1} has {len(entry)} columns != "
                f"{len(STEP_CSV_HEADER)}; refusing to interpret mid-file corruption"
            )
        complete_texts.append(entry)
    evidence = None
    if tail_bad:
        if not allow_partial_tail:
            raise TrainingEvidenceError(
                "steps.csv has a partially written tail; the audit path refuses silent repair"
            )
        if preserve_evidence:
            evidence_dir = path.parent / "evidence"
            evidence_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(raw).hexdigest()
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            evidence_path = evidence_dir / (
                f"steps.csv.partial-{stamp}-{digest[:16]}.bak"
            )
            if not evidence_path.is_file():
                tmp = evidence_path.with_name(evidence_path.name + ".tmp")
                with open(tmp, "wb") as fh:
                    fh.write(raw)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, evidence_path)
            evidence = {
                "path": str(evidence_path),
                "sha256": digest,
                "size_bytes": int(len(raw)),
            }
        else:
            evidence = {"sha256": hashlib.sha256(raw).hexdigest(),
                        "size_bytes": int(len(raw))}
    rows: list[dict] = []
    for entry in complete_texts:
        rows.append({field: entry[i] for i, field in enumerate(STEP_CSV_HEADER)})
    for idx, row in enumerate(rows, 1):
        try:
            step = int(row["step"])
        except (TypeError, ValueError) as exc:
            raise TrainingEvidenceError(
                f"steps.csv data row {idx} has invalid step: {row.get('step')!r}"
            ) from exc
        if step != idx:
            raise TrainingEvidenceError(
                f"steps.csv steps are not contiguous: data row {idx} has step={step}"
            )
    return rows, evidence


def _rewrite_steps_csv_prefix(path: Path, raw: bytes, n_complete_rows: int) -> None:
    """Keep the header and verified complete rows, atomically replacing a partial tail record."""
    lines = raw.splitlines(keepends=True)
    keep = 1 + int(n_complete_rows)
    prefix = b"".join(lines[:keep])
    if keep > 0 and not prefix.endswith(b"\n"):
        prefix += b"\n"
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(prefix)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _audit_step_rows(
    rows: list[dict],
    *,
    bundle: TrainingBundle,
    run_id: str,
    gpu: str,
    strategy: str,
    seed: int,
    provider: str,
    provider_classification: str,
    initial_params_sha: str,
    latest: dict | None,
    expected_steps: int | None = None,
) -> list[str]:
    """Verify step records, parameter digest chain, batch identity, and SDK counts row by row."""
    problems: list[str] = []
    expected_provider = (
        "not_applicable" if strategy == "gibbs" else str(provider)
    )
    if expected_steps is not None and len(rows) != int(expected_steps):
        problems.append(
            f"steps.csv row count {len(rows)} != {expected_steps}"
        )
    prev_after = None
    prev_wall = -1.0
    last_row = rows[-1] if rows else None
    for row in rows:
        try:
            step = int(row["step"])
            epoch = int(row["epoch"])
            batch = int(row["batch"])
            batch_size = int(row["batch_size"])
            seed_value = int(row["seed"])
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"Step row fields are unparseable: {row!r}: {exc}")
            break
        epoch_expected, batch_expected, offset = step_schedule(step)
        if epoch != epoch_expected or batch != batch_expected:
            problems.append(f"step {step}: epoch/batch does not match the schedule")
        if run_id != row.get("run_id"):
            problems.append(f"step {step}: run_id mismatch")
        if gpu != row.get("gpu"):
            problems.append(f"step {step}: gpu mismatch")
        if strategy != row.get("strategy"):
            problems.append(f"step {step}: strategy mismatch")
        if int(seed) != seed_value:
            problems.append(f"step {step}: seed mismatch")
        if batch_size != BATCH_SIZE:
            problems.append(f"step {step}: batch_size is not {BATCH_SIZE}")
        if row.get("provider") != expected_provider:
            problems.append(f"step {step}: provider {row.get('provider')!r} mismatch")
        if row.get("provider_classification") != provider_classification:
            problems.append(
                f"step {step}: provider_classification mismatch"
            )
        try:
            indices = bundle.orders[epoch_expected][
                offset:offset + BATCH_SIZE
            ]
            first = int(row["origin_first"])
            last = int(row["origin_last"])
            if first != int(indices[0]) or last != int(indices[-1]):
                problems.append(f"step {step}: origin_first/last does not match frozen orders")
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"step {step}: origin fields are unparseable: {exc}")
        before = str(row.get("theta_before_sha256"))
        after = str(row.get("theta_after_sha256"))
        if prev_after is None:
            if before != initial_params_sha:
                problems.append(
                    f"step {step}: theta_before does not match the initial parameter digest"
                )
        elif before != prev_after:
            problems.append(f"step {step}: theta_before is not chained to the previous step's theta_after")
        prev_after = after
        try:
            loss = float(row["train_loss"])
            grad_norm = float(row["grad_norm"])
            update_norm = float(row["update_norm"])
            wall = float(row["wall_seconds"])
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"step {step}: numeric fields are unparseable: {exc}")
            continue
        if not (math.isfinite(loss) and math.isfinite(grad_norm)
                and math.isfinite(update_norm)):
            problems.append(f"step {step}: training values are non-finite")
        if wall < prev_wall:
            problems.append(f"step {step}: wall_seconds moved backwards")
        prev_wall = wall
        if str(row.get("finite")) != "True":
            problems.append(f"step {step}: finite is not True")
        for field in ("sdk_calls_step", "sdk_samples_step"):
            try:
                if int(row[field]) < 0:
                    problems.append(f"step {step}: {field} is negative")
            except (KeyError, TypeError, ValueError):
                problems.append(f"step {step}: {field} is unparseable")
    if latest is not None:
        expected_step = int(latest.get("step", -1))
        if expected_step > 0:
            if not rows:
                problems.append("latest has training steps but steps.csv is empty")
            elif int(rows[-1]["step"]) != expected_step:
                problems.append(
                    f"steps.csv last step {rows[-1]['step']} != checkpoint {expected_step}"
                )
            elif not _row_matches_checkpoint(rows[-1], latest.get("last_row") or {}):
                problems.append("steps.csv last row does not match checkpoint last_row")
            if rows and last_row is not None:
                if rows[-1].get("theta_after_sha256") != latest.get("param_sha256"):
                    problems.append("Final-step theta_after does not match the checkpoint parameter SHA")
        expected_provider_latest = (
            "not_applicable" if strategy == "gibbs" else str(provider)
        )
        if latest.get("provider") != expected_provider_latest:
            problems.append("Checkpoint provider does not match the training request")
        try:
            sdk_calls = sum(int(r["sdk_calls_step"]) for r in rows)
            sdk_samples = sum(int(r["sdk_samples_step"]) for r in rows)
            if sdk_calls != int(latest.get("sdk_calls", -1)):
                problems.append(
                    f"SDK call total {sdk_calls} != checkpoint {latest.get('sdk_calls')}"
                )
            if sdk_samples != int(latest.get("sdk_samples", -1)):
                problems.append(
                    f"SDK sample total {sdk_samples} != checkpoint "
                    f"{latest.get('sdk_samples')}"
                )
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"SDK cumulative fields are unparseable: {exc}")
    return problems


def _epoch_summary_from_rows(rows: list[dict], epoch: int) -> dict:
    ep_rows = [r for r in rows if int(r["epoch"]) == int(epoch)]
    if len(ep_rows) != STEPS_PER_EPOCH:
        raise TrainingEvidenceError(
            f"Epoch {epoch} has only {len(ep_rows)} batches; cannot produce a complete summary"
        )
    losses = [float(r["train_loss"]) for r in ep_rows]
    return {
        "epoch": int(epoch),
        "n_batches": int(len(ep_rows)),
        "train_loss_mean": float(np.mean(losses)),
        "train_loss_std": float(np.std(losses)),
        "global_step_end": int((int(epoch) + 1) * STEPS_PER_EPOCH),
    }


def _check_epoch_summaries(
    run_dir: Path,
    rows: list[dict],
    *,
    repair: bool,
    recovery_note: str = "",
) -> tuple[list[dict], list[str]]:
    """Verify/rebuild the 10 epoch summaries; conflicts always HOLD, and only missing summaries are filled in."""
    records: list[dict] = []
    problems: list[str] = []
    rows_by_epoch = {
        e: [r for r in rows if int(r["epoch"]) == e] for e in range(EPOCHS)
    }
    for epoch in range(EPOCHS):
        path = run_dir / "epochs" / f"EPOCH_{epoch:02d}.json"
        ep_rows = rows_by_epoch[epoch]
        if len(ep_rows) not in (0, STEPS_PER_EPOCH):
            if path.is_file():
                problems.append(
                    f"Epoch {epoch} is incomplete but its summary file already exists; refusing to interpret"
                )
            continue
        expected = (
            _epoch_summary_from_rows(rows, epoch)
            if len(ep_rows) == STEPS_PER_EPOCH else None
        )
        if expected is None:
            if path.is_file():
                problems.append(f"Epoch {epoch} has no complete steps but its summary file exists")
            continue
        if path.is_file():
            try:
                actual = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                problems.append(f"Epoch {epoch} summary is unreadable: {exc}")
                continue
            for key in ("epoch", "n_batches", "global_step_end"):
                if int(actual.get(key, -1)) != int(expected[key]):
                    problems.append(
                        f"Epoch {epoch} summary {key} {actual.get(key)!r} != "
                        f"{expected[key]!r}"
                    )
            for key in ("train_loss_mean", "train_loss_std"):
                try:
                    ok = math.isclose(
                        float(actual.get(key)), float(expected[key]),
                        rel_tol=1e-12, abs_tol=1e-12,
                    )
                except (TypeError, ValueError):
                    ok = False
                if not ok:
                    problems.append(
                        f"Epoch {epoch} summary {key} conflicts with the complete steps records"
                    )
            records.append({
                "epoch": int(epoch),
                "path": str(path),
                "sha256": sha256_file(path),
                "status": "VERIFIED_EXISTING" if not problems else "CONFLICT",
            })
            continue
        if not repair:
            problems.append(f"Epoch {epoch} is missing its summary file")
            continue
        write_json(path, expected)
        digest = sha256_file(path)
        _append_training_recovery(
            run_dir, "REBUILD_EPOCH_SUMMARY",
            epoch=int(epoch), path=str(path), sha256=digest,
            proof="VERIFIED_95_STEPS_CSV", detail=str(recovery_note),
        )
        records.append({
            "epoch": int(epoch), "path": str(path), "sha256": digest,
            "status": "REBUILT_FROM_STEPS_CSV",
        })
    return records, problems


def _audit_training_completion(
    *,
    run_dir: Path,
    latest: dict,
    bundle: TrainingBundle,
    request: dict,
    identity: dict,
    provider: str,
    provider_classification: str,
    initial_params_sha: str,
    manifest: dict | None = None,
) -> dict:
    """Strictly verify 950-step completion evidence; COMPLETE_ALREADY cannot bypass this."""
    problems: list[str] = []
    steps_path = run_dir / "steps.csv"
    try:
        rows, evidence = _read_steps_csv(
            steps_path, allow_partial_tail=False, preserve_evidence=False,
        )
    except TrainingEvidenceError as exc:
        return {
            "schema": "GPU_FORECASTING_FORMAL_COMPLETION_AUDIT_V1",
            "all_pass": False,
            "problems": [str(exc)],
            "steps_rows": 0,
        }
    if evidence is not None:
        problems.append("steps.csv contains a partial write")
    problems.extend(_audit_step_rows(
        rows, bundle=bundle, run_id=str(latest.get("run_id")),
        gpu=str(request["gpu"]), strategy=str(request["strategy"]),
        seed=int(request["seed"]), provider=provider,
        provider_classification=provider_classification,
        initial_params_sha=initial_params_sha, latest=latest,
        expected_steps=UPDATES,
    ))
    summaries, summary_problems = _check_epoch_summaries(
        run_dir, rows, repair=False,
    )
    problems.extend(summary_problems)
    if int(latest.get("step", -1)) != UPDATES:
        problems.append(f"Final checkpoint step {latest.get('step')} != {UPDATES}")
    if not bool(latest.get("completed")):
        problems.append("Final checkpoint is not marked completed")
    if int(latest.get("epoch", -2)) != EPOCHS - 1 or \
            int(latest.get("batch", -2)) != STEPS_PER_EPOCH - 1:
        problems.append("Final checkpoint epoch/batch is not 10/95")
    if latest.get("identity") != identity:
        problems.append("Final checkpoint identity does not match the request")
    if manifest is not None and manifest.get("run_id") != latest.get("run_id"):
        problems.append("Final checkpoint run_id does not match run_manifest")
    model_params_sha = _param_sha256_from_state(latest.get("model_state") or {})
    if model_params_sha != latest.get("param_sha256"):
        problems.append("Final model parameter SHA does not match checkpoint param_sha256")
    if rows and latest.get("param_sha256") != rows[-1].get("theta_after_sha256"):
        problems.append("Final model does not match the last step's theta_after")
    if latest.get("last_row") is None:
        problems.append("Final checkpoint is missing last_row")
    expected_provider = "not_applicable" if str(request["strategy"]) == "gibbs" \
        else str(provider)
    if latest.get("provider") != expected_provider:
        problems.append("Final checkpoint provider does not match the training request")
    if str(request["strategy"]) == "sa" and provider == "real_sdk":
        expected_calls = UPDATES * BATCH_SIZE
        expected_samples = expected_calls * SA_CONFIG["samples_per_condition"]
        if int(latest.get("sdk_calls", -1)) != expected_calls:
            problems.append(
                f"Real SA SDK call count {latest.get('sdk_calls')} != {expected_calls}"
            )
        if int(latest.get("sdk_samples", -1)) != expected_samples:
            problems.append(
                f"Real SA returned sample count {latest.get('sdk_samples')} != "
                f"{expected_samples}"
            )
    if manifest is not None:
        for key, expected in (
            ("status", "COMPLETE"),
            ("completed", True),
            ("step", UPDATES),
            ("run_id", latest.get("run_id")),
            ("gpu", request["gpu"]),
            ("strategy", request["strategy"]),
            ("seed", int(request["seed"])),
            ("software_version", request["software_version"]),
        ):
            if manifest.get(key) != expected:
                problems.append(
                    f"run_manifest {key} {manifest.get(key)!r} != {expected!r}"
                )
        if manifest.get("request_identity") != request:
            problems.append("run_manifest request_identity does not match the current request")
        if manifest.get("identity") != identity:
            problems.append("run_manifest identity does not match the request")
        if manifest.get("params_sha256") != latest.get("param_sha256"):
            problems.append("run_manifest parameter SHA does not match the final checkpoint")
        if manifest.get("checkpoint_final_sha256") != sha256_file(
                run_dir / "checkpoints" / "latest.pt"):
            problems.append("run_manifest final checkpoint SHA mismatch")
        if manifest.get("steps_csv_sha256") != sha256_file(steps_path):
            problems.append("run_manifest steps.csv SHA mismatch")
        manifest_summaries = manifest.get("epoch_summaries")
        if isinstance(manifest_summaries, list):
            actual = {int(r["epoch"]): r.get("sha256") for r in summaries}
            for rec in manifest_summaries:
                epoch = int(rec.get("epoch", -1))
                if actual.get(epoch) != rec.get("sha256"):
                    problems.append(
                        f"run_manifest epoch {epoch} summary SHA mismatch"
                    )
    unique: list[str] = []
    for problem in problems:
        if problem not in unique:
            unique.append(problem)
    return {
        "schema": "GPU_FORECASTING_FORMAL_COMPLETION_AUDIT_V1",
        "all_pass": not unique,
        "problems": unique,
        "steps_rows": len(rows),
        "steps_csv_sha256": sha256_file(steps_path),
        "epoch_summaries": summaries,
        "params_sha256": latest.get("param_sha256"),
        "checkpoint_final_sha256": sha256_file(
            run_dir / "checkpoints" / "latest.pt"),
        "sdk_calls": int(latest.get("sdk_calls", 0)),
        "sdk_samples": int(latest.get("sdk_samples", 0)),
    }


def _validate_checkpoint_last_row(
    latest: dict,
    *,
    run_id: str,
    gpu: str,
    strategy: str,
    seed: int,
    provider: str,
    provider_classification: str,
    bundle: TrainingBundle,
) -> list[str]:
    problems: list[str] = []
    row = latest.get("last_row")
    step = int(latest.get("step", -1))
    if step < 1:
        return ["Checkpoint step is less than 1 but last_row validation was requested"]
    if not isinstance(row, dict):
        return [f"Checkpoint step {step} is missing last_row"]
    if int(row.get("step", -1)) != step:
        problems.append("last_row step does not match the checkpoint")
    epoch, batch, offset = step_schedule(step)
    if int(row.get("epoch", -1)) != epoch or int(row.get("batch", -1)) != batch:
        problems.append("last_row epoch/batch does not match the schedule")
    expected_provider = "not_applicable" if strategy == "gibbs" else provider
    checks = {
        "run_id": run_id, "gpu": gpu, "strategy": strategy,
        "seed": int(seed), "batch_size": BATCH_SIZE,
        "provider": expected_provider,
        "provider_classification": provider_classification,
    }
    for key, expected in checks.items():
        if row.get(key) != expected:
            problems.append(f"last_row {key} {row.get(key)!r} != {expected!r}")
    indices = bundle.orders[epoch][offset:offset + BATCH_SIZE]
    if int(row.get("origin_first", -1)) != int(indices[0]) or \
            int(row.get("origin_last", -1)) != int(indices[-1]):
        problems.append("last_row origin_first/last does not match frozen orders")
    if row.get("theta_after_sha256") != latest.get("param_sha256"):
        problems.append("last_row theta_after does not match the checkpoint parameter SHA")
    if not bool(row.get("finite")):
        problems.append("last_row finite is not True")
    return problems


def _recover_training_state(
    *,
    run_dir: Path,
    latest: dict,
    steps_path: Path,
    bundle: TrainingBundle,
    run_id: str,
    gpu: str,
    strategy: str,
    seed: int,
    provider: str,
    provider_classification: str,
    initial_params_sha: str,
) -> dict:
    """Align checkpoint with steps/epoch summaries; only uniquely provable single-step repair is allowed."""
    step_ckpt = int(latest.get("step", -1))
    if step_ckpt < 0:
        raise TrainingEvidenceError("Checkpoint step is invalid")
    model_params_sha = _param_sha256_from_state(latest.get("model_state") or {})
    if model_params_sha != latest.get("param_sha256"):
        raise TrainingEvidenceError("Checkpoint model parameter SHA does not match param_sha256")
    actions: list[dict] = []
    expected_provider = "not_applicable" if strategy == "gibbs" else provider
    if latest.get("provider") != expected_provider:
        raise TrainingEvidenceError("Checkpoint provider does not match the training request")
    if latest.get("run_id") != run_id or latest.get("gpu") != gpu or \
            latest.get("strategy") != strategy or int(latest.get("seed", -1)) != int(seed):
        raise TrainingEvidenceError("Checkpoint run identity does not match the current request")
    if step_ckpt > 0:
        row_problems = _validate_checkpoint_last_row(
            latest, run_id=run_id, gpu=gpu, strategy=strategy, seed=seed,
            provider=provider,
            provider_classification=provider_classification, bundle=bundle,
        )
        if row_problems:
            raise TrainingEvidenceError(
                "Checkpoint last_row cannot uniquely prove the missing step: "
                + "; ".join(row_problems[:6])
            )
    rows, evidence = _read_steps_csv(
        steps_path, allow_partial_tail=True, preserve_evidence=True,
    )
    n_rows = len(rows)
    if evidence is not None:
        _append_training_recovery(
            run_dir, "PRESERVE_PARTIAL_STEPS_CSV",
            sha256=evidence.get("sha256"),
            size_bytes=evidence.get("size_bytes"),
            evidence_path=evidence.get("path"),
            proof="ORIGINAL_BYTES_COPIED_BEFORE_REPAIR",
        )
        actions.append({"action": "PRESERVE_PARTIAL_STEPS_CSV", **evidence})
    if step_ckpt == 0:
        if n_rows != 0 or evidence is not None:
            raise TrainingEvidenceError(
                "Checkpoint is still at step 0, but steps.csv already has records or a partial write"
            )
    elif n_rows > step_ckpt:
        raise TrainingEvidenceError(
            f"steps.csv row count {n_rows} exceeds checkpoint step {step_ckpt}"
        )
    elif n_rows == step_ckpt:
        if evidence is not None:
            raise TrainingEvidenceError(
                "steps.csv already has a complete last row but still has an unexplainable partial tail write"
            )
        if not _row_matches_checkpoint(rows[-1], latest.get("last_row") or {}):
            raise TrainingEvidenceError(
                "steps.csv last row does not match checkpoint last_row"
            )
    elif n_rows == step_ckpt - 1:
        if evidence is not None:
            raw = steps_path.read_bytes()
            _rewrite_steps_csv_prefix(steps_path, raw, n_rows)
            _append_training_recovery(
                run_dir, "TRUNCATE_PARTIAL_STEPS_TAIL",
                complete_rows=int(n_rows), step=int(step_ckpt),
                proof="LAST_COMPLETE_ROW_EQUALS_CHECKPOINT_STEP_MINUS_ONE",
            )
            actions.append({
                "action": "TRUNCATE_PARTIAL_STEPS_TAIL",
                "complete_rows": int(n_rows),
            })
        _append_csv(steps_path, STEP_FIELDS, latest["last_row"])
        _append_training_recovery(
            run_dir, "STEP_CSV_APPEND_FROM_CHECKPOINT",
            step=int(step_ckpt), rows_before=int(n_rows),
            rows_after=int(step_ckpt),
            checkpoint_sha256=sha256_file(
                run_dir / "checkpoints" / "latest.pt"),
            proof="LATEST_PT_LAST_ROW_IDENTITY_AND_THETA_CHAIN",
        )
        actions.append({
            "action": "STEP_CSV_APPEND_FROM_CHECKPOINT",
            "step": int(step_ckpt),
        })
        rows, _ = _read_steps_csv(
            steps_path, allow_partial_tail=False, preserve_evidence=False,
        )
        if len(rows) != step_ckpt:
            raise TrainingEvidenceError("steps.csv row count still mismatches after single-step repair")
    else:
        raise TrainingEvidenceError(
            f"steps.csv has only {n_rows} rows for checkpoint step {step_ckpt}; "
            "more than one step is missing, so automatic recovery lacks uniqueness and is refused"
        )
    problems = _audit_step_rows(
        rows, bundle=bundle, run_id=run_id, gpu=gpu, strategy=strategy,
        seed=int(seed), provider=provider,
        provider_classification=provider_classification,
        initial_params_sha=initial_params_sha, latest=latest,
    )
    if problems:
        raise TrainingEvidenceError(
            "Training step evidence audit failed: " + "; ".join(problems[:8])
        )
    summaries, summary_problems = _check_epoch_summaries(
        run_dir, rows, repair=True,
        recovery_note="resume: verified steps.csv",
    )
    if summary_problems:
        raise TrainingEvidenceError(
            "Epoch summary audit failed: " + "; ".join(summary_problems[:8])
        )
    return {
        "rows": rows,
        "epoch_summaries": summaries,
        "recovery_actions": actions,
        "step_count": len(rows),
    }


def _build_completion_manifest(
    *,
    run_dir: Path,
    latest: dict,
    request: dict,
    identity: dict,
    provider_classification: str,
    audit: dict,
) -> dict:
    latest_file = run_dir / "checkpoints" / "latest.pt"
    rec = {
        "schema": SCHEMA,
        "status": "COMPLETE",
        "run_kind": "FORMAL_950",
        "diagnostic_slice": False,
        "max_updates": None,
        "run_id": latest.get("run_id"),
        "gpu": request["gpu"],
        "strategy": request["strategy"],
        "seed": int(request["seed"]),
        "step": UPDATES,
        "completed": True,
        "request_identity": request,
        "identity": identity,
        "provider": request["provider"],
        "provider_classification": provider_classification,
        "software_version": request["software_version"],
        "params_sha256": latest.get("param_sha256"),
        "model_hash": latest.get("model_hash"),
        "checkpoint_final_sha256": sha256_file(latest_file),
        "steps_csv_sha256": sha256_file(run_dir / "steps.csv"),
        "steps_rows": int(audit.get("steps_rows", 0)),
        "epoch_summaries": audit.get("epoch_summaries", []),
        "training_evidence": {
            "schema": audit.get("schema"),
            "all_pass": bool(audit.get("all_pass")),
            "steps_rows": int(audit.get("steps_rows", 0)),
            "steps_csv_sha256": audit.get("steps_csv_sha256"),
            "epoch_summaries": audit.get("epoch_summaries", []),
            "sdk_calls": int(audit.get("sdk_calls", 0)),
            "sdk_samples": int(audit.get("sdk_samples", 0)),
        },
        "formal_training_executed": True,
        "formal_training_started": True,
        "formal_training_completed": True,
        "formal_scientific_training": True,
        "created_utc": utcnow(),
    }
    return rec


def run_full_training(
    *,
    gpu: str,
    strategy: str,
    seed: int = DEFAULT_SEED,
    assembly_path=None,
    research_root=None,
    output_dir=None,
    execute: bool = False,
    confirm_token: str | None = None,
    i_understand_full_cost: bool = False,
    diagnostic_slice: bool = False,
    max_updates: int | None = None,
    sa_provider: str = "frozen",
    allow_real_sdk: bool = False,
    resume: bool = True,
    anchor_mode: str = "e00",
    torch_threads: int | None = None,
    sa_ledger=None,
    sa_budget_category: str = "training",
    sa_run_id: str | None = None,
) -> dict:
    """Execute full training or a diagnostic slice.

    By default ``execute=False`` only returns a plan. Formal 950-step training requires
    ``confirm_token=EXECUTE_FULL_950_UPDATES`` and ``i_understand_full_cost``;
    a diagnostic slice requires ``diagnostic_slice=True``, at most 20 steps, and the token
    ``EXECUTE_DIAGNOSTIC_SLICE``; its result is explicitly labeled
    ``DIAGNOSTIC_SLICE_NOT_FORMAL_TRAINING``.
    """
    if gpu not in GPUS:
        raise FullTrainingError(f"Unauthorized GPU: {gpu}")
    if strategy not in STRATEGY_LABEL:
        raise FullTrainingError(f"Unauthorized strategy: {strategy}")
    if int(seed) not in SEEDS:
        raise FullTrainingError(f"Unauthorized seed: {seed}")
    if sa_provider not in ("frozen", "mock", "real_sdk"):
        raise FullTrainingError(f"Unknown SA provider: {sa_provider}")
    if anchor_mode not in ("e00", "frozen_step0"):
        raise FullTrainingError(f"Unknown anchor_mode: {anchor_mode}")

    out = Path(output_dir) if output_dir is not None else default_output_dir(
        gpu, strategy, seed
    )
    plan = plan_full_training(
        gpu=gpu, strategy=strategy, seed=seed, output_dir=out,
        sa_provider=sa_provider,
    )
    if not execute:
        return plan

    if max_updates is not None:
        if not diagnostic_slice:
            raise FullTrainingError("max_updates is only allowed with diagnostic_slice=True")
        if int(max_updates) < 1 or int(max_updates) > MAX_DIAGNOSTIC_SLICE_UPDATES:
            raise FullTrainingError(
                f"Diagnostic slice step count must be in 1..{MAX_DIAGNOSTIC_SLICE_UPDATES}"
            )
        if confirm_token != DIAGNOSTIC_SLICE_TOKEN:
            raise FullTrainingError(
                f"Diagnostic slice requires confirmation token {DIAGNOSTIC_SLICE_TOKEN}"
            )
    else:
        if not i_understand_full_cost:
            raise FullTrainingError("Formal 950-step training requires explicit confirmation of compute scope and cost")
        if confirm_token != FULL_RUN_TOKEN:
            raise FullTrainingError(f"Formal training requires confirmation token {FULL_RUN_TOKEN}")

    if strategy == "sa":
        if sa_provider == "real_sdk":
            if not allow_real_sdk:
                raise FullTrainingError("Real SA training requires explicit allow_real_sdk=True")
            if sa_ledger is None:
                raise FullTrainingError(
                    "Real SA training requires a persistent ledger; unregistered calls must not be issued"
                )
        elif max_updates is None:
            raise FullTrainingError(
                "Formal SA 950-step training requires the real Kaiwu provider; "
                "frozen/mock providers are only for short offline regression"
            )
    if strategy == "gibbs":
        sa_provider = "not_applicable"

    torch = _torch()
    if torch_threads is not None:
        torch.set_num_threads(int(torch_threads))
    manifest = load_assembly(assembly_path)
    root = resolve_research_root(research_root)
    bundle = load_training_bundle(gpu, seed, manifest, root)
    protocol = load_protocol(manifest, root)

    provider_classification = (
        REAL_SDK_CLASSIFICATION if strategy == "sa" and sa_provider == "real_sdk"
        else FROZEN_SAMPLE_CLASSIFICATION if strategy == "sa" and sa_provider == "frozen"
        else MOCK_CLASSIFICATION if strategy == "sa" and sa_provider == "mock"
        else "NOT_APPLICABLE_GIBBS"
    )
    identity = _base_identity(
        bundle, sa_provider if strategy == "sa" else "",
        provider_classification, protocol["protocol_sha256"],
    )

    out.mkdir(parents=True, exist_ok=True)
    run_dir = out
    default_run_id = _run_id(
        gpu, strategy, seed,
        max_updates=max_updates,
    )
    run_id = str(sa_run_id) if sa_run_id else default_run_id
    request = _training_request_identity(
        gpu=gpu,
        strategy=strategy,
        seed=int(seed),
        provider=sa_provider if strategy == "sa" else "not_applicable",
        provider_classification=provider_classification,
        data_identity=identity,
        protocol_sha256=protocol["protocol_sha256"],
        anchor_mode=anchor_mode,
        max_updates=max_updates,
        software_version=__version__,
        torch_version=str(torch.__version__),
    )
    completed_manifest = run_dir / "run_manifest.json"
    reused = _check_existing_manifest(
        manifest_path=completed_manifest, request=request, run_dir=run_dir,
        bundle=bundle,
    )
    if reused is not None:
        return reused

    if strategy == "sa" and sa_provider == "real_sdk":
        planned_calls = (
            UPDATES if max_updates is None else int(max_updates)
        ) * BATCH_SIZE
        sa_ledger.begin_run(
            run_id=run_id, category=sa_budget_category,
            planned_calls=int(planned_calls),
            metadata={
                "purpose": (
                    "CLIENT_REAL_SA_TRAINING_DIAGNOSTIC_SLICE"
                    if max_updates is not None
                    else "CLIENT_FORMAL_950_REAL_SA_TRAINING"
                ),
                "gpu": gpu, "strategy": strategy, "seed": int(seed),
                "anchor_mode": anchor_mode,
                "max_updates": max_updates,
                "provider": sa_provider,
                "provider_classification": provider_classification,
            },
        )

    latest = _load_latest(run_dir) if resume else None
    if latest is None and (run_dir / "checkpoints" / "latest.pt").is_file() and not resume:
        raise FullTrainingError(f"{run_dir} already has a checkpoint; resume=False refuses to overwrite")

    if latest is not None:
        if latest.get("schema") != CHECKPOINT_SCHEMA:
            raise FullTrainingError("latest checkpoint schema mismatch")
        for key, expected in (
            ("run_id", run_id), ("gpu", gpu), ("strategy", strategy),
            ("seed", int(seed)),
        ):
            if latest.get(key) != expected:
                raise FullTrainingError(
                    f"latest checkpoint {key} mismatch: {latest.get(key)} != {expected}"
                )
        if latest.get("identity") != identity:
            raise FullTrainingError("latest checkpoint data/sampling identity mismatch")
        model = FrozenTorchCRBM(latest["model_state"])
        opt = build_optimizer(model)
        opt.load_state_dict(latest["optimizer_state"])
        torch.set_rng_state(latest["torch_rng_state"])
        np.random.set_state(latest["numpy_rng_state"])
        random.setstate(latest["python_rng_state"])
        step_done = int(latest["step"])
        epoch_done = int(latest["epoch"])
        batch_done = int(latest["batch"])
        cumulative_wall = float(latest.get("cumulative_wall_seconds", 0.0))
        sdk_calls = int(latest.get("sdk_calls", 0))
        sdk_samples = int(latest.get("sdk_samples", 0))
        sdk_failures = int(latest.get("sdk_failures", 0))
        sampling_seconds = float(latest.get("sampling_seconds", 0.0))
        compute_seconds = float(latest.get("compute_seconds", 0.0))
        if latest.get("provider") != (sa_provider if strategy == "sa" else "not_applicable"):
            raise FullTrainingError("latest checkpoint provider mismatch")
        resumed_from = step_done
    else:
        if anchor_mode == "frozen_step0":
            entry = find_asset(
                manifest, role="REGRESSION_CHECKPOINT", gpu=gpu,
                seed=seed, strategy=strategy,
            )
            anchor_path = asset_path(entry, root)
            anchor = load_frozen_checkpoint(anchor_path)
            model = FrozenTorchCRBM(anchor["model_state"])
            anchor_params = _param_sha256_from_state(anchor["model_state"])
            if anchor_params != bundle.identity["e00_params_sha256"]:
                raise FullTrainingError("Frozen STEP_0000 anchor does not match the E00 parameter identity")
            torch.set_rng_state(anchor["torch_rng_state"])
            np.random.set_state(anchor["numpy_rng_state"])
            random.setstate(anchor["python_rng_state"])
        else:
            model = FrozenTorchCRBM(bundle.initial_checkpoint["model_state"])
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))
            random.seed(int(seed))
        opt = build_optimizer(model)
        step_done = 0
        epoch_done = 0
        batch_done = -1
        cumulative_wall = 0.0
        sdk_calls = 0
        sdk_samples = 0
        sdk_failures = 0
        sampling_seconds = 0.0
        compute_seconds = 0.0
        resumed_from = 0
        # Match authoritative training: save step 0 (including RNG state) first, then run 1..950.
        payload = _checkpoint_payload(
            run_id=run_id, gpu=gpu, strategy=strategy, seed=seed,
            step=0, epoch=0, batch=-1, model=model, opt=opt,
            identity=identity, provider=sa_provider if strategy == "sa" else "not_applicable",
            provider_classification=provider_classification,
            sdk_calls=0, sdk_samples=0, sdk_failures=0,
            sampling_seconds=0.0, compute_seconds=0.0,
            cumulative_wall=0.0, last_row=None,
        )
        _save_checkpoint(payload, run_dir, 0)

    initial_payload = latest if latest is not None else payload
    steps_path = run_dir / "steps.csv"
    recovered_state = _recover_training_state(
        run_dir=run_dir, latest=initial_payload, steps_path=steps_path,
        bundle=bundle, run_id=run_id, gpu=gpu, strategy=strategy, seed=int(seed),
        provider=sa_provider if strategy == "sa" else "not_applicable",
        provider_classification=provider_classification,
        initial_params_sha=str(bundle.identity["e00_params_sha256"]),
    )
    steps_rows = recovered_state["rows"]

    if step_done >= UPDATES:
        if max_updates is not None:
            raise FullTrainingError(
                "Diagnostic slice request hit a completed 950-step checkpoint; a fresh output directory is required"
            )
        audit = _audit_training_completion(
            run_dir=run_dir,
            latest=initial_payload,
            bundle=bundle,
            request=request,
            identity=identity,
            provider=sa_provider if strategy == "sa" else "not_applicable",
            provider_classification=provider_classification,
            initial_params_sha=str(bundle.identity["e00_params_sha256"]),
            manifest=None,
        )
        if not audit.get("all_pass"):
            raise FullTrainingError(
                "950-step completion evidence verification failed: " + "; ".join(
                    audit.get("problems", [])[:8]
                )
            )
        rec = _build_completion_manifest(
            run_dir=run_dir, latest=initial_payload, request=request,
            identity=identity,
            provider_classification=provider_classification, audit=audit,
        )
        write_json(completed_manifest, rec)
        return {
            "schema": SCHEMA,
            "status": "COMPLETE_ALREADY",
            "run_id": run_id,
            "output_dir": str(out),
            "manifest": rec,
            "manifest_path": str(completed_manifest),
            "manifest_sha256": sha256_file(completed_manifest),
            "formal_training_executed": True,
            "formal_training_started": True,
            "formal_training_completed": True,
            "formal_scientific_training": True,
            "diagnostic_slice": False,
            "classification": "FORMAL_FULL_TRAINING_COMPLETE",
            "reused_existing_completion": True,
            "completion_audit": audit,
        }

    if latest is not None and bool(latest.get("completed")):
        raise FullTrainingError("latest checkpoint is marked completed but run_manifest.json is missing")

    end_step = UPDATES if max_updates is None else min(
        UPDATES, step_done + int(max_updates)
    )
    slice_mode = max_updates is not None
    loop_t0 = time.monotonic()
    executed = 0
    last_row = initial_payload.get("last_row")
    last_epoch_summary = None

    for step in range(step_done + 1, end_step + 1):
        epoch, batch, offset = step_schedule(step)
        indices = bundle.orders[epoch][offset:offset + BATCH_SIZE]
        if indices.size != BATCH_SIZE:
            raise FullTrainingError(f"step {step}: batch size {indices.size}")
        v_data = torch.as_tensor(bundle.bits[indices], dtype=torch.float32)
        condition = torch.as_tensor(bundle.conditions[indices], dtype=torch.float32)
        theta_before = model.theta()
        theta_sha_before = _param_sha256_from_state({
            k: torch.as_tensor(v, dtype=torch.float32)
            for k, v in model.state_arrays().items()
        })
        t_step = time.monotonic()
        sampling_step = 0.0
        sdk_calls_step = 0
        sdk_samples_step = 0
        sdk_failures_step = 0
        if strategy == "gibbs":
            opt.zero_grad()
            v_neg = v_data.detach()
            with torch.no_grad():
                for _ in range(K_CD):
                    h_prob = torch.sigmoid(
                        v_neg @ model.W + model.effective_hidden(condition)
                    )
                    hidden = (h_prob > torch.rand_like(h_prob)).float()
                    v_prob = torch.sigmoid(
                        hidden @ model.W.t() + model.effective_visible(condition)
                    )
                    v_neg = (v_prob > torch.rand_like(v_prob)).float()
            loss = (
                model.free_energy(v_data, condition).mean()
                - model.free_energy(v_neg, condition).mean()
            )
            if not torch.isfinite(loss):
                raise FullTrainingError(f"step {step}: Gibbs loss is non-finite")
            # Diagnostic statistics must use the positive/negative phases from the model before the update;
            # the order of gradients and parameter updates matches the frozen gibbs_update exactly.
            pos = positive_stats(model, v_data, condition)
            b_eff = model.effective_hidden(condition)
            r_neg = torch.sigmoid(v_neg @ model.W + b_eff)
            bs = v_neg.shape[0]
            neg = {
                "mu_v": v_neg.mean(0).detach(),
                "mu_h": r_neg.mean(0).detach(),
                "M_vh": (v_neg.t() @ r_neg / bs).detach(),
                "U_stat": (v_neg.t() @ condition / bs).detach(),
                "V_stat": (r_neg.t() @ condition / bs).detach(),
            }
            loss.backward()
            grads = {
                name: param.grad.detach().clone()
                for name, param in zip(PARAM_NAMES, model.parameters())
            }
            grad_norm = math.sqrt(sum(
                float(g.to(torch.float64).pow(2).sum()) for g in grads.values()
            ))
            opt.step()
            opt.zero_grad()
            extra = {"v_neg": v_neg.detach().cpu().numpy().astype(np.float32)}
            provider_step = "not_applicable"
        else:
            if sa_provider == "frozen":
                sres = _frozen_sa_samples(
                    manifest, root, gpu=gpu, seed=seed, step=step,
                    indices=indices, v_data=np.asarray(v_data.detach().cpu().numpy()),
                    theta_before=theta_before,
                )
            elif sa_provider == "mock":
                sres = _mock_sa_samples(
                    model, v_data, condition, step=step, gpu=gpu, seed=seed
                )
            else:
                sres = _real_sdk_samples(
                    model, v_data, condition, step=step, gpu=gpu, seed=seed,
                    ledger=sa_ledger, ledger_category=sa_budget_category,
                    ledger_run_id=run_id,
                )
            sampling_step = float(sres.get("wall_seconds", 0.0))
            sdk_calls_step = int(sres.get("sdk_calls", 0))
            sdk_samples_step = int(sres.get("returned_samples", 0))
            sdk_failures_step = int(sres.get("sdk_failures", 0))
            samples = sres["v_samples"]
            pos = positive_stats(model, v_data, condition)
            neg = negative_stats_from_samples(model, samples, condition)
            # Diagnostic loss must use the model before the parameter update, matching the frozen
            # scientific steps.csv f_pos_mean/f_neg_mean/train_loss definitions; gradients still come
            # from the already computed positive/negative phase statistics and are unaffected by this diagnostic computation order.
            with torch.no_grad():
                f_pos = model.free_energy(v_data, condition)
                c_flat = condition.repeat_interleave(
                    SA_CONFIG["samples_per_condition"], dim=0
                )
                v_flat = samples.reshape(-1, DV)
                f_neg = model.free_energy(v_flat, c_flat)
                loss = f_pos.mean() - f_neg.mean()
            grads = assemble_grads(pos, neg)
            grad_norm = _set_grads(model, grads)
            opt.step()
            opt.zero_grad()
            extra = {
                "v_samples": samples.detach().cpu().numpy().astype(np.float32),
                "h_samples": sres["h_samples"].detach().cpu().numpy().astype(np.int8),
            }
            provider_step = sa_provider

        theta_after = model.theta()
        theta_sha_after = _param_sha256_from_state({
            k: torch.as_tensor(v, dtype=torch.float32)
            for k, v in model.state_arrays().items()
        })
        delta = theta_after - theta_before
        update_norm = float(np.linalg.norm(delta))
        finite = bool(
            math.isfinite(float(loss.detach()))
            and math.isfinite(float(grad_norm))
            and math.isfinite(update_norm)
            and np.all(np.isfinite(theta_after))
        )
        if not finite:
            raise FullTrainingError(f"step {step}: non-finite values")
        sdk_calls += sdk_calls_step
        sdk_samples += sdk_samples_step
        sdk_failures += sdk_failures_step
        sampling_seconds += sampling_step
        compute_step = max(0.0, time.monotonic() - t_step - sampling_step)
        compute_seconds += compute_step
        diag_saved = False
        if step in DIAGNOSTIC_STEPS:
            _save_diagnostic(
                run_dir, step=step, epoch=epoch, batch=batch,
                indices=indices, v_data=v_data, condition=condition,
                theta_before=theta_before, theta_after=theta_after,
                delta=delta, pos=pos, neg=neg, grads=grads,
                provider=provider_step,
                classification=provider_classification,
                extra=extra,
            )
            diag_saved = True
        wall = cumulative_wall + (time.monotonic() - loop_t0)
        row = {
            "run_id": run_id, "gpu": gpu, "strategy": strategy,
            "seed": int(seed), "epoch": epoch, "batch": batch, "step": step,
            "batch_size": BATCH_SIZE,
            "theta_before_sha256": theta_sha_before,
            "theta_after_sha256": theta_sha_after,
            "train_loss": float(loss.detach()),
            "grad_norm": float(grad_norm),
            "update_norm": update_norm,
            "provider": provider_step,
            "provider_classification": provider_classification,
            "sdk_calls_step": sdk_calls_step,
            "sdk_samples_step": sdk_samples_step,
            "finite": True,
            "diagnostic_saved": diag_saved,
            "origin_first": int(indices[0]),
            "origin_last": int(indices[-1]),
            "wall_seconds": float(wall),
        }
        payload = _checkpoint_payload(
            run_id=run_id, gpu=gpu, strategy=strategy, seed=seed,
            step=step, epoch=epoch, batch=batch, model=model, opt=opt,
            identity=identity,
            provider=sa_provider if strategy == "sa" else "not_applicable",
            provider_classification=provider_classification,
            sdk_calls=sdk_calls, sdk_samples=sdk_samples,
            sdk_failures=sdk_failures, sampling_seconds=sampling_seconds,
            compute_seconds=compute_seconds, cumulative_wall=wall,
            last_row=row, completed=(max_updates is None and step == UPDATES),
        )
        _save_checkpoint(payload, run_dir, step)
        _append_csv(steps_path, STEP_FIELDS, row)
        steps_rows.append(row)
        last_row = row
        step_done = step
        epoch_done = epoch
        batch_done = batch
        executed += 1
        if step % STEPS_PER_EPOCH == 0:
            summary = _epoch_summary_from_rows(steps_rows, epoch)
            last_epoch_summary = summary
            write_json(run_dir / "epochs" / f"EPOCH_{epoch:02d}.json", summary)

    formal_completed = bool(max_updates is None and step_done == UPDATES)
    completion_audit = None
    if formal_completed:
        final_payload = _load_latest(run_dir)
        if final_payload is None:
            raise FullTrainingError("Formal training completed but the final checkpoint cannot be read")
        completion_audit = _audit_training_completion(
            run_dir=run_dir, latest=final_payload, bundle=bundle,
            request=request, identity=identity,
            provider=sa_provider if strategy == "sa" else "not_applicable",
            provider_classification=provider_classification,
            initial_params_sha=str(bundle.identity["e00_params_sha256"]),
            manifest=None,
        )
        if not completion_audit.get("all_pass"):
            raise FullTrainingError(
                "950-step completion evidence verification failed: " + "; ".join(
                    completion_audit.get("problems", [])[:8]
                )
            )
    status = "COMPLETE" if formal_completed else (
        "PARTIAL_DIAGNOSTIC_SLICE" if slice_mode else "TRAINING_RUNNING_PARTIAL"
    )
    latest_out = run_dir / "checkpoints" / "latest.pt"
    result = {
        "schema": SCHEMA,
        "status": status,
        "run_kind": request["run_kind"],
        "diagnostic_slice": bool(slice_mode),
        "max_updates": None if max_updates is None else int(max_updates),
        "run_id": run_id,
        "gpu": gpu,
        "strategy": strategy,
        "seed": int(seed),
        "output_dir": str(out),
        "updates_executed": int(executed),
        "step": int(step_done),
        "epoch": int(epoch_done),
        "batch": int(batch_done),
        "resumed_from_step": int(resumed_from),
        "provider": sa_provider if strategy == "sa" else "not_applicable",
        "provider_classification": provider_classification,
        "sdk_calls": int(sdk_calls),
        "sdk_samples": int(sdk_samples),
        "sdk_failures": int(sdk_failures),
        "training_executed_this_invocation": int(executed) > 0,
        "diagnostic_training_executed": bool(slice_mode and int(executed) > 0),
        "formal_training_started": bool(
            not slice_mode and (int(resumed_from) > 0 or int(executed) > 0)
        ),
        "formal_training_executed": bool(formal_completed),
        "formal_training_completed": bool(formal_completed),
        "formal_scientific_training": bool(formal_completed),
        "classification": (
            "FORMAL_FULL_TRAINING_COMPLETE" if formal_completed
            else "DIAGNOSTIC_SLICE_NOT_FORMAL_TRAINING" if slice_mode
            else "PARTIAL_RUN_NOT_FORMAL_TRAINING"
        ),
        "protocol": protocol,
        "identity": identity,
        "request_identity": request,
        "software_version": __version__,
        "params_sha256": (
            last_row.get("theta_after_sha256") if last_row is not None
            else (latest.get("param_sha256") if latest is not None else None)
        ),
        "checkpoint_final_sha256": sha256_file(latest_out),
        "last_epoch_summary": last_epoch_summary,
        "checkpoint_steps": checkpoint_steps(),
        "torch_version": str(torch.__version__),
        "torch_threads": int(torch.get_num_threads()),
        "actual_sdk_calls_this_release": int(sdk_calls),
        "note": (
            "Full-training entry point actually executed; a diagnostic slice must not be described as formal 950-step scientific retraining."
            if slice_mode else
            "Full 950-step scientific training completed." if status == "COMPLETE" else
            "Training is not yet complete; it can be resumed from the latest checkpoint."
        ),
    }
    if formal_completed:
        assert completion_audit is not None
        manifest = _build_completion_manifest(
            run_dir=run_dir, latest=final_payload, request=request,
            identity=identity,
            provider_classification=provider_classification,
            audit=completion_audit,
        )
        write_json(completed_manifest, manifest)
        result["manifest"] = manifest
        result["completion_audit"] = completion_audit
        result["manifest_path"] = str(completed_manifest)
        result["manifest_sha256"] = sha256_file(completed_manifest)
    elif status == "PARTIAL_DIAGNOSTIC_SLICE":
        manifest = dict(result)
        manifest["completed"] = False
        manifest["created_utc"] = utcnow()
        manifest["steps_csv_sha256"] = sha256_file(steps_path)
        manifest["checkpoint_final_sha256"] = sha256_file(latest_out)
        write_json(completed_manifest, manifest)
        result["manifest_path"] = str(completed_manifest)
        result["manifest_sha256"] = sha256_file(completed_manifest)
    return result


# -----------------------------------------------------------------------------
# Regression helper: field-by-field comparison with the frozen S43 diagnostic
# -----------------------------------------------------------------------------
def compare_with_frozen_diagnostic(run_dir, assembly: dict, root: Path,
                                   *, gpu: str, seed: int, strategy: str,
                                   step: int, atol: float = 0.0) -> dict:
    """Compare this module's diagnostics with the frozen diagnostic field by field; byte-exact by default."""
    local = Path(run_dir) / "diagnostics" / f"STEP_{int(step):04d}.npz"
    if not local.is_file():
        raise FullTrainingError(f"Local diagnostic does not exist: {local}")
    entry = find_asset(
        assembly, role="REGRESSION_DIAGNOSTIC", gpu=gpu, seed=seed,
        strategy=strategy, step=step,
    )
    frozen = asset_path(entry, root)
    checks = []
    with np.load(local, allow_pickle=False) as a, np.load(frozen, allow_pickle=False) as b:
        for name in (
            "indices", "v_data", "theta_before", "theta_after", "delta",
            "pos_v_mean", "pos_r_mean", "pos_M_vh", "pos_U_stat", "pos_V_stat",
            "neg_strategy_mu_v", "neg_strategy_mu_h", "neg_strategy_M_vh",
            "neg_strategy_U_stat", "neg_strategy_V_stat",
            "grad_strategy_quadratic_coef", "grad_strategy_linear_bias",
            "grad_strategy_visible_condition_coef",
            "grad_strategy_hidden_condition_coef",
        ):
            if name not in b.files:
                continue
            actual = np.asarray(a[name])
            expected = np.asarray(b[name])
            if actual.shape != expected.shape:
                checks.append({
                    "name": name, "status": "MISMATCH_SHAPE",
                    "actual_shape": list(actual.shape),
                    "expected_shape": list(expected.shape),
                })
                continue
            max_abs = float(np.max(np.abs(
                actual.astype(np.float64) - expected.astype(np.float64)
            ))) if actual.size else 0.0
            exact = bool(np.array_equal(actual, expected))
            status = "BYTE_EXACT" if exact else (
                "NUMERIC_EQUIVALENT" if max_abs <= atol else "MISMATCH"
            )
            checks.append({
                "name": name, "status": status,
                "max_abs_diff": max_abs,
            })
    if not checks:
        classification = "NO_REFERENCE"
    elif all(c["status"] == "BYTE_EXACT" for c in checks):
        classification = "BYTE_EXACT"
    elif all(c["status"] in ("BYTE_EXACT", "NUMERIC_EQUIVALENT") for c in checks):
        classification = "NUMERIC_EQUIVALENT"
    else:
        classification = "MISMATCH"
    return {
        "schema": "P2_FINAL_B2_R1_FULL_TRAINING_STEP_COMPARISON_V1",
        "gpu": gpu, "seed": int(seed), "strategy": strategy, "step": int(step),
        "tolerance_abs": float(atol),
        "classification": classification,
        "checks": checks,
        "local": str(local),
        "frozen_reference": entry["source_relative_path"],
    }
