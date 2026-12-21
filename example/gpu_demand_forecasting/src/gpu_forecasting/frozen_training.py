"""Source-anchored single-step and short-sequence replay of frozen research training.

This module is strictly separate from customer general training (the
NumPy float64 implementation in ``training.py``):

* Frozen training replay uses the frozen ``.pt`` state dict, frozen float32
  model, frozen ``torch_rng_state``, frozen per-epoch ``orders.npz``, CD-5
  positive/negative phases, and plain SGD (lr 0.01, batch 32, no
  momentum/weight decay/clipping);
* Frozen SA training replay reads the 32x32 visible samples registered in
  diagnostics, reconstructs analytic negative-phase statistics via Visible-RB,
  and applies the same SGD update; it issues no real SDK calls;
* Only single-step and short-sequence replay (at most 10 steps) is allowed;
  formal 950-step training is never executed;
* Every field carries a ``BYTE_EXACT`` / ``NUMERIC_EQUIVALENT`` / ``MISMATCH``
  label; the real-SDK part is marked separately as ``PENDING_REAL_SDK``, and
  offline replay is not treated as real-machine SDK verification.

Frozen training replay depends on ``torch``; if it is not installed an
explicit error is raised, with no silent fallback.
"""
from __future__ import annotations

import numpy as np

from .io import file_record, sha256_array, sha256_file

PARAM_NAMES = (
    "quadratic_coef",
    "linear_bias",
    "visible_condition_coef",
    "hidden_condition_coef",
)
GRAD_KEYS = {
    "quadratic_coef": "grad_strategy_quadratic_coef",
    "linear_bias": "grad_strategy_linear_bias",
    "visible_condition_coef": "grad_strategy_visible_condition_coef",
    "hidden_condition_coef": "grad_strategy_hidden_condition_coef",
}
VISIBLE_DIM = 28
HIDDEN_DIM = 8
BATCH_SIZE = 32
MAX_REPLAY_STEPS = 10
BYTE_EXACT = "BYTE_EXACT"
NUMERIC_EQUIVALENT = "NUMERIC_EQUIVALENT"
MISMATCH = "MISMATCH"


class FrozenReplayError(RuntimeError):
    """Frozen training replay identity, asset, or numeric mismatch."""


def _torch():
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise FrozenReplayError(
            "Frozen training replay requires torch; install torch>=2.0 "
            "(not forced by the main dependencies)"
        ) from exc
    return torch


def load_frozen_checkpoint(path) -> dict:
    """Read a frozen ``.pt`` checkpoint (read-only, CPU, weights_only=False)."""
    torch = _torch()
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        raise FrozenReplayError(f"Frozen checkpoint does not exist: {p}")
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    for key in ("model_state", "torch_rng_state"):
        if key not in ckpt:
            raise FrozenReplayError(f"{p} is missing {key}")
    for name in PARAM_NAMES:
        if name not in ckpt["model_state"]:
            raise FrozenReplayError(f"{p} model_state is missing {name}")
        if ckpt["model_state"][name].ndim not in (1, 2):
            raise FrozenReplayError(f"{p} {name} has an unexpected shape")
    return ckpt


class FrozenTorchCRBM:
    """Minimal replay wrapper for the frozen float32 conditional CRBM.

    Semantics match the frozen ``kaiwu.torch_plugin``: negative-phase
    hidden/visible layers use Bernoulli sampling with
    ``prob > torch.rand_like(prob)``; free energy is
    ``F(v)=-(v*a_eff).sum - softplus(vW+b_eff).sum``.
    """

    def __init__(self, state: dict) -> None:
        torch = _torch()
        self.torch = torch
        self.W = torch.nn.Parameter(state["quadratic_coef"].clone())
        self.linear_bias = torch.nn.Parameter(state["linear_bias"].clone())
        self.U = torch.nn.Parameter(state["visible_condition_coef"].clone())
        self.V = torch.nn.Parameter(state["hidden_condition_coef"].clone())
        if self.linear_bias.numel() != VISIBLE_DIM + HIDDEN_DIM:
            raise FrozenReplayError("linear_bias must be 28+8=36-dimensional")
        if self.W.shape not in (
            (VISIBLE_DIM, HIDDEN_DIM),
            (HIDDEN_DIM, VISIBLE_DIM),
        ):
            raise FrozenReplayError(f"quadratic_coef has an unexpected shape: {tuple(self.W.shape)}")
        if self.W.shape != (VISIBLE_DIM, HIDDEN_DIM):
            # Frozen state is [Dv,Dh]; transpose explicitly instead of relying
            # on broadcasting.
            self.W.data = self.W.data.t().contiguous()

    @property
    def visible_bias(self):
        return self.linear_bias[:VISIBLE_DIM]

    @property
    def hidden_bias(self):
        return self.linear_bias[VISIBLE_DIM:]

    def _condition(self, condition):
        torch = self.torch
        c = torch.as_tensor(np.asarray(condition), dtype=torch.float32)
        if c.ndim == 1:
            c = c.unsqueeze(0)
        return c

    def effective_visible(self, condition):
        return self.visible_bias.unsqueeze(0) + self._condition(condition) @ self.U.t()

    def effective_hidden(self, condition):
        return self.hidden_bias.unsqueeze(0) + self._condition(condition) @ self.V.t()

    def get_hidden(self, visible, condition) -> tuple:
        """Return ``(visible, hidden probability)``; Bernoulli sampling is performed explicitly by the caller."""
        torch = self.torch
        prob = torch.sigmoid(visible @ self.W + self.effective_hidden(condition))
        return visible, prob

    def get_visible(self, hidden, condition) -> tuple:
        torch = self.torch
        prob = torch.sigmoid(hidden @ self.W.t() + self.effective_visible(condition))
        return prob, hidden

    def gibbs_step(self, visible, condition):
        torch = self.torch
        _, h_prob = self.get_hidden(visible, condition)
        hidden = (h_prob > torch.rand_like(h_prob)).float()
        v_prob, _ = self.get_visible(hidden, condition)
        return (v_prob > torch.rand_like(v_prob)).float()

    def free_energy(self, visible, condition):
        torch = self.torch
        a_eff = self.effective_visible(condition)
        b_eff = self.effective_hidden(condition)
        hidden_input = visible @ self.W + b_eff
        return -(visible * a_eff).sum(-1) - torch.nn.functional.softplus(hidden_input).sum(-1)

    def theta(self) -> np.ndarray:
        parts = [self.W, self.linear_bias, self.U, self.V]
        return np.concatenate([
            p.detach().cpu().numpy().astype(np.float64).ravel() for p in parts
        ])

    def parameters(self):
        return [self.W, self.linear_bias, self.U, self.V]

    def state_arrays(self) -> dict:
        return {
            "quadratic_coef": self.W.detach().cpu().numpy().copy(),
            "linear_bias": self.linear_bias.detach().cpu().numpy().copy(),
            "visible_condition_coef": self.U.detach().cpu().numpy().copy(),
            "hidden_condition_coef": self.V.detach().cpu().numpy().copy(),
        }


def build_optimizer(model: FrozenTorchCRBM):
    torch = model.torch
    return torch.optim.SGD(
        model.parameters(),
        lr=0.01,
        momentum=0.0,
        dampening=0.0,
        weight_decay=0.0,
        nesterov=False,
    )


def _compare_arrays(name: str, actual, expected, *, atol: float = 0.0) -> dict:
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if a.shape != e.shape:
        return {
            "name": name,
            "status": MISMATCH,
            "shape_actual": list(a.shape),
            "shape_expected": list(e.shape),
        }
    maxdiff = float(np.max(np.abs(a - e))) if a.size else 0.0
    exact = bool(np.array_equal(np.asarray(actual), np.asarray(expected)))
    status = BYTE_EXACT if exact else (NUMERIC_EQUIVALENT if maxdiff <= atol else MISMATCH)
    return {
        "name": name,
        "status": status,
        "max_abs_diff": maxdiff,
        "actual_sha256": sha256_array(a),
        "expected_sha256": sha256_array(e),
    }


def _identity_checks(
    checkpoint: dict,
    *,
    conditions: np.ndarray,
    conditions_path,
    bits: np.ndarray | None,
    orders_path=None,
) -> dict:
    identity = checkpoint.get("identity", {}) or {}
    checks = {"registered_identity_keys": sorted(identity.keys())}

    def check(name: str, value, expected):
        if expected is None:
            checks[name] = {"status": "NOT_REGISTERED"}
        elif value == expected:
            checks[name] = {"status": "MATCH", "sha256": value}
        else:
            checks[name] = {"status": "MISMATCH", "actual": value, "expected": expected}
            raise FrozenReplayError(f"Frozen identity mismatch: {name} {value} != {expected}")

    if conditions_path is not None:
        check(
            "train_conds_file_sha256",
            sha256_file(conditions_path),
            identity.get("train_conds_sha256"),
        )
    if bits is not None:
        check(
            "train_gray_bits_sha256",
            sha256_array(np.asarray(bits, dtype=np.float32)),
            identity.get("train_gray_bits_sha256"),
        )
    if orders_path is not None:
        check(
            "orders_file_sha256",
            sha256_file(orders_path),
            identity.get("orders_file_sha256"),
        )
    return checks


def replay_gibbs(
    run_dir,
    derived_dir,
    *,
    max_steps: int = 10,
    codec_path=None,
    orders_path=None,
) -> dict:
    """Replay steps 1..max_steps of Gibbs training with the frozen CD-5 recipe.

    Required assets: ``run_dir/checkpoints/STEP_0000.pt``,
    ``derived_dir/train_conds.npy``, the frozen ``train_gray_bits`` inside
    ``codec_path`` (the codec NPZ path cannot be guessed and must be provided
    explicitly by the caller), and ``orders_path``.
    """
    torch = _torch()
    from pathlib import Path

    run = Path(run_dir)
    derived = Path(derived_dir)
    if int(max_steps) < 1 or int(max_steps) > MAX_REPLAY_STEPS:
        raise FrozenReplayError(
            f"Frozen replay step count must be in 1..{MAX_REPLAY_STEPS}; "
            "formal 950-step training is forbidden"
        )
    if codec_path is None or orders_path is None:
        raise FrozenReplayError("Gibbs replay requires explicit --codec and --orders frozen assets")
    codec = Path(codec_path)
    with np.load(codec, allow_pickle=False) as z:
        if "train_gray_bits" not in z:
            raise FrozenReplayError(f"{codec} is missing frozen train_gray_bits")
        bits = np.asarray(z["train_gray_bits"], dtype=np.float32)
    conditions_path = derived / "train_conds.npy"
    if not conditions_path.is_file():
        raise FrozenReplayError(f"Condition asset does not exist: {conditions_path}")
    conditions = np.asarray(np.load(conditions_path), dtype=np.float32)
    if bits.shape[0] != conditions.shape[0]:
        raise FrozenReplayError("Frozen training bits and conditions row counts do not match")
    with np.load(orders_path, allow_pickle=False) as z:
        epochs = sorted(k for k in z.files if k.startswith("epoch_"))
        orders = np.stack([np.asarray(z[k], dtype=np.int64) for k in epochs], axis=0)
    if orders.ndim != 2 or orders.shape[1] != bits.shape[0]:
        raise FrozenReplayError(f"Frozen orders shape is invalid: {orders.shape}")

    ckpt = load_frozen_checkpoint(run / "checkpoints" / "STEP_0000.pt")
    identity_checks = _identity_checks(
        ckpt,
        conditions=conditions,
        conditions_path=conditions_path,
        bits=bits,
        orders_path=orders_path,
    )
    model = FrozenTorchCRBM(ckpt["model_state"])
    optimizer = build_optimizer(model)
    torch.set_rng_state(ckpt["torch_rng_state"])
    steps_per_epoch = bits.shape[0] // BATCH_SIZE
    if steps_per_epoch < 1:
        raise FrozenReplayError("Training samples are insufficient to form a batch of 32")

    step_records = []
    all_exact = True
    compared = 0
    for step in range(1, int(max_steps) + 1):
        epoch = (step - 1) // steps_per_epoch
        batch = (step - 1) % steps_per_epoch
        if epoch >= orders.shape[0]:
            raise FrozenReplayError(f"Step {step} exceeds the 10 epochs of frozen orders")
        indices = orders[epoch][batch * BATCH_SIZE:(batch + 1) * BATCH_SIZE]
        v_data = torch.as_tensor(bits[indices], dtype=torch.float32)
        cond = torch.as_tensor(conditions[indices], dtype=torch.float32)
        theta_before = model.theta()
        optimizer.zero_grad()
        v_neg = v_data.detach()
        for _ in range(5):
            v_neg = model.gibbs_step(v_neg, cond)
        loss = model.free_energy(v_data, cond).mean() - model.free_energy(v_neg, cond).mean()
        loss.backward()
        grads = {
            name: param.grad.detach().cpu().numpy().astype(np.float64).copy()
            for name, param in zip(PARAM_NAMES, model.parameters())
        }
        optimizer.step()
        theta_after = model.theta()
        record = {
            "step": step,
            "epoch": epoch + 1,
            "batch": batch + 1,
            "batch_size": int(indices.size),
            "indices_sha256": sha256_array(indices),
            "theta_before_sha256": sha256_array(theta_before),
            "theta_after_sha256": sha256_array(theta_after),
            "delta_sha256": sha256_array(theta_after - theta_before),
            "grad_sha256": {k: sha256_array(v) for k, v in grads.items()},
            "checks": [],
        }
        diag_path = run / "diagnostics" / f"STEP_{step:04d}.npz"
        if diag_path.is_file():
            compared += 1
            with np.load(diag_path, allow_pickle=False) as z:
                record["checks"].append(_compare_arrays("indices", indices, z["indices"]))
                record["checks"].append(_compare_arrays("theta_after", theta_after, z["theta_after"]))
                record["checks"].append(
                    _compare_arrays("delta", theta_after - theta_before, z["delta"])
                )
                for name in PARAM_NAMES:
                    key = GRAD_KEYS[name]
                    if key in z.files:
                        record["checks"].append(_compare_arrays(f"grad_{name}", grads[name], z[key]))
                if "v_neg" in z.files:
                    record["checks"].append(
                        _compare_arrays("v_neg", v_neg.detach().cpu().numpy(), z["v_neg"])
                    )
        ckpt_path = run / "checkpoints" / f"STEP_{step:04d}.pt"
        if ckpt_path.is_file():
            model_ckpt = load_frozen_checkpoint(ckpt_path)["model_state"]
            actual = model.state_arrays()
            for name in PARAM_NAMES:
                record["checks"].append(
                    _compare_arrays(f"checkpoint_{name}", actual[name], model_ckpt[name].numpy())
                )
        status = (
            BYTE_EXACT
            if all(c["status"] == BYTE_EXACT for c in record["checks"])
            else (
                NUMERIC_EQUIVALENT
                if all(c["status"] in (BYTE_EXACT, NUMERIC_EQUIVALENT) for c in record["checks"])
                else MISMATCH
            )
        ) if record["checks"] else "NO_REFERENCE"
        record["status"] = status
        all_exact = all_exact and status in (BYTE_EXACT, "NO_REFERENCE")
        step_records.append(record)

    return {
        "schema": "GPU_FORECASTING_FROZEN_TRAINING_REPLAY_V1",
        "label": "FROZEN_TRAINING_REPLAY_DISTINCT_FROM_CUSTOMER_GENERAL_TRAINING",
        "strategy": "GIBBS_CD5",
        "run_dir": str(run),
        "derived_dir": str(derived),
        "codec": file_record(codec),
        "orders": file_record(orders_path),
        "train_conds": file_record(conditions_path),
        "checkpoint": file_record(run / "checkpoints" / "STEP_0000.pt"),
        "identity_checks": identity_checks,
        "torch_version": str(torch.__version__),
        "numerics": "TORCH_FLOAT32_FROZEN_STATE_DICT_AND_RNG",
        "cd_k": 5,
        "lr": 0.01,
        "batch_size": BATCH_SIZE,
        "momentum": 0.0,
        "weight_decay": 0.0,
        "grad_clip": None,
        "formal_training_updates": 0,
        "replay_updates": int(max_steps),
        "steps": step_records,
        "diagnostics_compared": compared,
        "classification": BYTE_EXACT if all_exact else (
            NUMERIC_EQUIVALENT
            if all(r["status"] in (BYTE_EXACT, NUMERIC_EQUIVALENT, "NO_REFERENCE") for r in step_records)
            else MISMATCH
        ),
        "real_sdk_status": "NOT_APPLICABLE_GIBBS",
    }


def replay_sa(
    run_dir,
    derived_dir,
    *,
    max_steps: int = 10,
) -> dict:
    """Reconstruct single-step SA Visible-RB updates from the 32x32 visible samples registered in diagnostics.

    This is an analytic statistics replay, not a real SDK call: ``v_samples``
    were already registered by the frozen run, and replay only verifies
    byte-for-byte consistency of negative-phase statistics, gradient sign, and
    SGD update.
    """
    torch = _torch()
    from pathlib import Path

    run = Path(run_dir)
    derived = Path(derived_dir)
    if int(max_steps) < 1 or int(max_steps) > MAX_REPLAY_STEPS:
        raise FrozenReplayError(f"Frozen replay step count must be in 1..{MAX_REPLAY_STEPS}")
    conditions_path = derived / "train_conds.npy"
    if not conditions_path.is_file():
        raise FrozenReplayError(f"Condition asset does not exist: {conditions_path}")
    conditions = np.asarray(np.load(conditions_path), dtype=np.float32)
    ckpt = load_frozen_checkpoint(run / "checkpoints" / "STEP_0000.pt")
    identity_checks = _identity_checks(
        ckpt,
        conditions=conditions,
        conditions_path=conditions_path,
        bits=None,
        orders_path=None,
    )
    model = FrozenTorchCRBM(ckpt["model_state"])
    optimizer = build_optimizer(model)

    diag_files = sorted((run / "diagnostics").glob("STEP_*.npz"))
    available = {int(p.stem.split("_")[1]): p for p in diag_files}
    # Replay must be contiguous from the STEP_0000 checkpoint: stop at the
    # first gap, because theta_before from a later independent diagnostic must
    # not be treated as the current model state.
    selected = []
    for s in range(1, int(max_steps) + 1):
        if s not in available:
            break
        with np.load(available[s], allow_pickle=False) as z:
            if "v_samples" not in z.files:
                break
        selected.append(s)
    if not selected:
        raise FrozenReplayError("No SA diagnostic steps can be replayed contiguously from STEP_0000")

    records = []
    all_exact = True
    for step in selected:
        with np.load(available[step], allow_pickle=False) as z:
            indices = np.asarray(z["indices"], dtype=np.int64)
            v_data_np = np.asarray(z["v_data"], dtype=np.float32)
            v_samples_np = np.asarray(z["v_samples"], dtype=np.float32)
            theta_before = model.theta()
            theta_reference = np.asarray(z["theta_before"], dtype=np.float64)
            records_theta_check = [_compare_arrays("theta_before", theta_before, theta_reference)]
            v_data = torch.as_tensor(v_data_np, dtype=torch.float32)
            cond = torch.as_tensor(conditions[indices], dtype=torch.float32)
            samples = torch.as_tensor(v_samples_np, dtype=torch.float32)
            a_eff = model.effective_visible(cond)
            b_eff = model.effective_hidden(cond)
            r_pos = torch.sigmoid(v_data @ model.W + b_eff)
            batch = v_data.shape[0]
            pos = {
                "mu_v": v_data.mean(0),
                "mu_h": r_pos.mean(0),
                "M_vh": v_data.t() @ r_pos / batch,
                "U_stat": v_data.t() @ cond / batch,
                "V_stat": r_pos.t() @ cond / batch,
            }
            r_all = torch.sigmoid(samples @ model.W + b_eff[:, None, :])
            n_samples = samples.shape[1]
            mu_v_cond = samples.mean(1)
            mu_h_cond = r_all.mean(1)
            neg = {
                "mu_v": mu_v_cond.mean(0),
                "mu_h": mu_h_cond.mean(0),
                "M_vh": torch.einsum("bsi,bsj->bij", samples, r_all).mean(0) / n_samples,
                "U_stat": mu_v_cond.t() @ cond / batch,
                "V_stat": mu_h_cond.t() @ cond / batch,
            }
            grads = {
                "quadratic_coef": neg["M_vh"] - pos["M_vh"],
                "linear_bias": torch.cat([
                    neg["mu_v"] - pos["mu_v"], neg["mu_h"] - pos["mu_h"],
                ]),
                "visible_condition_coef": neg["U_stat"] - pos["U_stat"],
                "hidden_condition_coef": neg["V_stat"] - pos["V_stat"],
            }
            optimizer.zero_grad()
            for name, param in zip(PARAM_NAMES, model.parameters()):
                param.grad = grads[name].detach().clone()
            optimizer.step()
            theta_after = model.theta()
            record = {
                "step": step,
                "indices_sha256": sha256_array(indices),
                "v_data_sha256": sha256_array(v_data_np),
                "v_samples_sha256": sha256_array(v_samples_np),
                "theta_before_sha256": sha256_array(theta_before),
                "theta_after_sha256": sha256_array(theta_after),
                "delta_sha256": sha256_array(theta_after - theta_before),
                "checks": records_theta_check,
            }
            record["checks"].append(_compare_arrays("theta_after", theta_after, z["theta_after"]))
            record["checks"].append(_compare_arrays("delta", theta_after - theta_before, z["delta"]))
            for name in PARAM_NAMES:
                key = GRAD_KEYS[name]
                if key in z.files:
                    record["checks"].append(
                        _compare_arrays(f"grad_{name}", grads[name].detach().cpu().numpy(), z[key])
                    )
            record["status"] = (
                BYTE_EXACT
                if all(c["status"] == BYTE_EXACT for c in record["checks"])
                else (
                    NUMERIC_EQUIVALENT
                    if all(c["status"] in (BYTE_EXACT, NUMERIC_EQUIVALENT) for c in record["checks"])
                    else MISMATCH
                )
            )
            all_exact = all_exact and record["status"] == BYTE_EXACT
            records.append(record)

    return {
        "schema": "GPU_FORECASTING_FROZEN_TRAINING_REPLAY_V1",
        "label": "FROZEN_TRAINING_REPLAY_DISTINCT_FROM_CUSTOMER_GENERAL_TRAINING",
        "strategy": "SA256_N32_VISIBLE_RB",
        "run_dir": str(run),
        "derived_dir": str(derived),
        "train_conds": file_record(conditions_path),
        "checkpoint": file_record(run / "checkpoints" / "STEP_0000.pt"),
        "identity_checks": identity_checks,
        "torch_version": str(torch.__version__),
        "numerics": "TORCH_FLOAT32_FROZEN_STATE_DICT_ANALYTIC_VISIBLE_RB",
        "negative_estimator": "VISIBLE_RB_32_SAMPLES_PER_CONDITION",
        "gradient_sign": "NEGATIVE_MINUS_POSITIVE",
        "lr": 0.01,
        "batch_size": BATCH_SIZE,
        "formal_training_updates": 0,
        "replay_updates": len(records),
        "sdk_calls": 0,
        "steps": records,
        "classification": BYTE_EXACT if all_exact else (
            NUMERIC_EQUIVALENT
            if all(r["status"] in (BYTE_EXACT, NUMERIC_EQUIVALENT) for r in records)
            else MISMATCH
        ),
        "real_sdk_status": "PENDING_REAL_SDK",
        "real_sdk_note": "Negative-phase samples come from frozen diagnostic registration; end-to-end calls to the real Kaiwu SDK still require independent verification in the customer environment.",
    }


def run_frozen_replay(
    run_dir,
    derived_dir,
    *,
    strategy: str = "auto",
    max_steps: int = 10,
    codec_path=None,
    orders_path=None,
) -> dict:
    """Select Gibbs or SA replay from the directory name/diagnostic assets."""
    from pathlib import Path

    name = str(Path(run_dir)).upper()
    if strategy == "auto":
        if "SA256" in name or "SA_TRAINED" in name:
            strategy = "sa"
        elif "GIBBS" in name or "CD5" in name:
            strategy = "gibbs"
        else:
            raise FrozenReplayError(
                f"Cannot infer strategy from {run_dir}; specify --strategy gibbs|sa explicitly"
            )
    if strategy == "gibbs":
        return replay_gibbs(
            run_dir, derived_dir, max_steps=max_steps,
            codec_path=codec_path, orders_path=orders_path,
        )
    if strategy == "sa":
        return replay_sa(run_dir, derived_dir, max_steps=max_steps)
    raise FrozenReplayError(f"Unknown frozen replay strategy {strategy}")
