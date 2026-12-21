"""Explicit adapter layer for the Kaiwu SA solver (does not load or call a real SDK by default).

The frozen configuration uses 37 spins, initial temperature 1.0, cooling factor
0.5, executed temperature 0.5, 256 iterations per temperature and 32 samples
per call. **Training and inference budgets differ**:

* training: 1 call x 32 samples per condition, giving 32 negative-phase visible
  samples used by the Visible-RB estimator (hidden statistics are computed
  analytically from those visible samples);
* inference: 64 calls x 32 samples = 2048 joint samples per Origin-Seed.

The frozen SA results use Kaiwu 1.4.4. SDK availability, license and real-machine
access in the customer environment must be confirmed separately; this package
makes no real calls by default and never silently falls back to Gibbs or local SA.

This module provides two solver entry points:

* ``KaiwuSDKBackend``: the real Kaiwu 1.4.4 adapter, lazily importing
  ``kaiwu.sampler.SimulatedAnnealingSampler`` with parameters identical to the
  frozen SDK configuration;
* user plugin: ``solve(J, seed, call_index)`` for offline tests or customer
  solvers.

Both retain duplicate samples without deduplication, energy filtering or
post-hoc solution selection.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import os
import time
from pathlib import Path
from dataclasses import dataclass, fields

import numpy as np

from .ising import N_SPINS, IsingProblem, build_ising, decode_spins
from ..sa_ledger import SALedger
from ..seeds import sdk_seed

NOMINAL_TEMPERATURE = 0.5
EFFECTIVE_TEMPERATURE = 1.0
SAMPLES_PER_CALL = 32
CALLS_PER_ORIGIN = 64
TRAINING_SAMPLES_PER_CONDITION = 32
TRAINING_CALLS_PER_CONDITION = 1
SA_PLUGIN_ENV = "GPU_FORECASTING_SA_SOLVER"
KAIWU_EXPECTED_VERSION = "1.4.4"


class SAError(RuntimeError):
    """SA configuration, plugin or output error."""


class SAUnavailableError(SAError):
    """Kaiwu SA solver is not installed or configured."""


@dataclass(frozen=True)
class SAConfig:
    initial_temperature: float = 1.0
    alpha: float = 0.5
    cutoff_temperature: float = 0.50000000005
    iterations_per_t: int = 256
    size_limit: int = 32
    process_num: int = 32
    executed_temperatures: tuple[float, ...] = (0.5,)
    effective_target_temperature: float = 1.0
    samples_per_call: int = 32
    calls_per_origin: int = 64
    n_spins: int = N_SPINS
    purpose: str = "inference"  # inference | training
    samples_per_condition: int = 32
    calls_per_condition: int = 1

    def validate(self) -> None:
        if self.purpose not in ("inference", "training"):
            raise SAError(f"Unknown SA config purpose {self.purpose}")
        if self.n_spins != N_SPINS:
            raise SAError(f"n_spins must be {N_SPINS}")
        if not 0.0 < self.alpha <= 1.0:
            raise SAError("alpha must lie in (0,1]")
        if not 0.0 < self.cutoff_temperature <= self.initial_temperature:
            raise SAError("cutoff temperature must lie in (0, initial temperature]")
        # Frozen solver parameters are part of the reproducible protocol; do
        # not silently accept modified temperature/cooling/size settings.
        expected = {
            "initial_temperature": 1.0,
            "alpha": 0.5,
            "cutoff_temperature": 0.50000000005,
            "iterations_per_t": 256,
            "size_limit": 32,
            "process_num": 32,
            "effective_target_temperature": 1.0,
        }
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise SAError(
                    f"Frozen SA protocol requires {name}={value!r}, got {getattr(self, name)!r}")
        if tuple(float(x) for x in self.executed_temperatures) != (0.5,):
            raise SAError("Frozen SA protocol requires executed_temperatures=(0.5,)")
        if self.purpose == "training":
            if self.samples_per_condition != TRAINING_SAMPLES_PER_CONDITION:
                raise SAError("Frozen SA training uses 32 samples per condition")
            if self.calls_per_condition != TRAINING_CALLS_PER_CONDITION:
                raise SAError("Frozen SA training uses 1 call per condition")
            if self.samples_per_call != TRAINING_SAMPLES_PER_CONDITION:
                raise SAError("Frozen SA training uses 32 samples per call")
        else:
            if self.samples_per_call != SAMPLES_PER_CALL:
                raise SAError("Frozen SA inference uses 32 samples per call")
            if self.calls_per_origin != CALLS_PER_ORIGIN:
                raise SAError("Frozen SA inference uses 64 calls per Origin-Seed")
            if self.samples_per_call * self.calls_per_origin != 2048:
                raise SAError("Inference sample budget must be 2048 per Origin-Seed")

    @classmethod
    def from_mapping(cls, payload: dict, *, purpose: str = "inference") -> "SAConfig":
        """Construct from YAML/dict, filtering unknown keys and explicitly setting the purpose."""
        if not isinstance(payload, dict):
            raise SAError("SA config must be a dictionary")
        allowed = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in payload.items() if k in allowed}
        if "executed_temperatures" in kwargs:
            kwargs["executed_temperatures"] = tuple(float(x) for x in kwargs["executed_temperatures"])
        kwargs["purpose"] = purpose
        return cls(**kwargs)

    def training(self) -> "SAConfig":
        """Return a training-purpose copy (32 samples per condition)."""
        return SAConfig.from_mapping(
            {f.name: getattr(self, f.name) for f in fields(self)},
            purpose="training",
        )


def environment_status() -> dict:
    """Inspect the environment only; do not import the solver plugin or make any calls."""
    module = os.environ.get(SA_PLUGIN_ENV)
    status = {
        "plugin_env": SA_PLUGIN_ENV,
        "plugin_configured": bool(module),
        "plugin_module": module or None,
        "kaiwu_importable": False,
        "kaiwu_version": None,
        "expected_kaiwu_version": KAIWU_EXPECTED_VERSION,
        "real_sdk_call_authorized": False,
        "default_calls": 0,
    }
    try:
        version = importlib.metadata.version("kaiwu")
        status["kaiwu_version"] = version
        status["kaiwu_importable"] = True
    except Exception:
        pass
    return status


def license_status() -> dict:
    """Read-only probe of the Kaiwu license file and machine-binding checks; never displays license contents.

    ``verify_license`` is an authorization check, not an SA sampling call. This
    function does not initialize, upload credentials or create any files; it
    returns only file presence, size, SHA256 and verification results.
    """
    status = {
        "license_file_present": False,
        "license_file_size_bytes": None,
        "license_sha256": None,
        "verification": {},
        "verification_all_ok": False,
        "license_contents_printed": False,
        "credentials_transmitted": 0,
        "interactive_terminal_required": False,
        "note": ("License is reused under the original authorization; it is not printed, saved, packaged or transmitted."),
    }
    try:
        import kaiwu
        from kaiwu.license import verify_license

        lic = Path(kaiwu.__file__).resolve().parent / "license.lic"
        status["license_file_present"] = lic.is_file()
        if lic.is_file():
            status["license_file_size_bytes"] = lic.stat().st_size
            h = hashlib.sha256()
            with open(lic, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            status["license_sha256"] = h.hexdigest()
        for code in (28, 37, 40):
            try:
                verify_license(code)
                status["verification"][str(code)] = "OK_NO_ERROR"
            except Exception as exc:  # noqa: BLE001 - record only the type, never echo contents
                status["verification"][str(code)] = type(exc).__name__
        status["verification_all_ok"] = all(
            v == "OK_NO_ERROR" for v in status["verification"].values()
        ) and bool(status["verification"])
    except Exception as exc:  # noqa: BLE001
        status["verification"]["error"] = type(exc).__name__
    return status


def load_solver_plugin(module_name: str | None = None):
    """Load a user-supplied SA plugin; the module must expose ``solve(J, seed, call_index)``."""
    name = module_name or os.environ.get(SA_PLUGIN_ENV)
    if not name:
        raise SAUnavailableError(
            "No SA solver configured. Set GPU_FORECASTING_SA_SOLVER or pass module_name; "
            "this software does not bundle the Kaiwu SDK."
        )
    module = importlib.import_module(name)
    solve = getattr(module, "solve", None)
    if not callable(solve):
        raise SAUnavailableError(f"Plugin {name} does not provide a callable solve(J, seed, call_index)")
    return solve


def _kaiwu_version() -> str | None:
    try:
        return importlib.metadata.version("kaiwu")
    except Exception:
        return None


def _kaiwu_module_origin() -> str | None:
    """Distinguish a real disk-installed Kaiwu from test/in-memory mock modules.

    A real installation provides a file path in ``find_spec``; modules injected
    in tests with ``types.ModuleType`` typically have no ``__spec__`` or have
    ``origin`` None. This check is used only for result identity metadata and
    does not change the solver call path.
    """
    try:
        spec = importlib.util.find_spec("kaiwu")
    except Exception:
        return None
    origin = getattr(spec, "origin", None)
    if not origin or str(origin) in ("built-in", "frozen"):
        return None
    return str(origin)


class KaiwuSDKBackend:
    """Real Kaiwu 1.4.4 ``SimulatedAnnealingSampler`` adapter.

    ``kaiwu`` is imported only when the user explicitly constructs this object
    and calls ``solve``. Parameters match the frozen training sampler exactly;
    raw ``(32,37)`` spins are returned without post-processing.
    """

    def __init__(
        self,
        config: SAConfig | None = None,
        *,
        expected_version: str = KAIWU_EXPECTED_VERSION,
        allow_version_mismatch: bool = False,
        ledger: SALedger | None = None,
        ledger_category: str = "diagnostic_recovery",
        ledger_run_id: str | None = None,
    ) -> None:
        self.config = config or SAConfig()
        self.config.validate()
        self.calls = 0
        self.samples = 0
        self.failures = 0
        self.expected_version = str(expected_version)
        self.allow_version_mismatch = bool(allow_version_mismatch)
        self.ledger = ledger
        self.ledger_category = str(ledger_category)
        self.ledger_run_id = ledger_run_id
        if self.ledger is not None and not self.ledger_run_id:
            raise SAError("A persistent ledger requires ledger_run_id")
        self.sdk_module_origin = _kaiwu_module_origin()
        version = _kaiwu_version()
        if version is None:
            raise SAUnavailableError("Kaiwu SDK not detected; cannot use the real SA backend")
        if version != self.expected_version and not self.allow_version_mismatch:
            raise SAUnavailableError(
                f"Kaiwu version {version} does not match the frozen version {self.expected_version}; "
                "pass allow_version_mismatch=True explicitly if this mismatch is acceptable"
            )

    def solve(self, J: np.ndarray, *, seed: int, call_index: int,
              context: dict | None = None) -> np.ndarray:
        J = np.asarray(J, dtype=np.float64)
        n = int(self.config.n_spins)
        if J.shape != (n, n):
            raise SAError(f"J shape must be [{n},{n}]")
        if not np.allclose(J, J.T, rtol=0.0, atol=0.0):
            raise SAError("Ising matrix is not exactly symmetric")
        from kaiwu.sampler import SimulatedAnnealingSampler

        attempt = None
        if self.ledger is not None:
            attempt = self.ledger.reserve(
                category=self.ledger_category,
                run_id=str(self.ledger_run_id),
                context={
                    "seed": int(seed), "call_index": int(call_index),
                    **(context or {}),
                },
            )
        self.calls += 1
        t0 = time.monotonic()
        try:
            sampler = SimulatedAnnealingSampler(
                initial_temperature=float(self.config.initial_temperature),
                alpha=float(self.config.alpha),
                cutoff_temperature=float(self.config.cutoff_temperature),
                iterations_per_t=int(self.config.iterations_per_t),
                size_limit=int(self.config.size_limit),
                flag_evolution_history=False,
                verbose=False,
                rand_seed=int(seed),
                process_num=int(self.config.process_num),
            )
            out = sampler.solve(J, negtail_flip=False, sort_solutions=False)
            spins = np.asarray(out, dtype=np.float64)
            if spins.ndim != 2 or spins.shape[1] != n:
                raise SAError(f"Kaiwu output shape {spins.shape}, expected [S,{n}]")
            if spins.shape[0] != int(self.config.samples_per_call):
                raise SAError(
                    f"Kaiwu output sample count {spins.shape[0]}, "
                    f"expected {self.config.samples_per_call}"
                )
            if not np.all(np.isin(spins, [-1, 1])):
                raise SAError("Kaiwu output is not ±1 spins")
            if not np.all(spins[:, -1] == 1):
                raise SAError("Kaiwu auxiliary spin is not fixed at +1")
        except Exception as exc:  # noqa: BLE001 - preserve the original failure, never silently fall back
            self.failures += 1
            if attempt is not None:
                self.ledger.finish(
                    attempt, ok=False, samples=0,
                    wall_seconds=time.monotonic() - t0,
                    error=f"{type(exc).__name__}: {str(exc)[:600]}",
                )
            raise SAError(f"Kaiwu SA call failed: {exc}") from exc
        dt = time.monotonic() - t0
        self.samples += int(spins.shape[0])
        if attempt is not None:
            self.ledger.finish(
                attempt, ok=True, samples=int(spins.shape[0]),
                wall_seconds=float(dt),
                meta={
                    "J_sha256": _sha256_array(J),
                    "H_mean": float(
                        -np.einsum("bi,ij,bj->b", spins, J, spins).mean()
                    ),
                    "sdk_module_origin": self.sdk_module_origin,
                    "config": {
                        "initial_temperature": self.config.initial_temperature,
                        "alpha": self.config.alpha,
                        "cutoff_temperature": self.config.cutoff_temperature,
                        "iterations_per_t": self.config.iterations_per_t,
                        "size_limit": self.config.size_limit,
                        "process_num": self.config.process_num,
                    },
                },
            )
        return spins


@dataclass
class KaiwuSAAdapter:
    """Thin adapter responsible only for counting, seeding and output validation; no built-in SA algorithm.

    ``identity`` must be explicitly declared by the caller:

    * ``KAIWU_SDK_SIMULATED_ANNEALING``: wraps the real Kaiwu 1.4.4 SDK;
    * ``KAIWU_SA_EXTERNAL_PLUGIN``: wraps a customer-supplied offline/external plugin.

    The identity describes only the solver source, does not change the statistical
    model, and must never label plugin or mock results as real SDK results.
    """

    solve_callable: object
    config: SAConfig = SAConfig()
    identity: str = "KAIWU_SA_EXTERNAL_PLUGIN"
    backend_name: str = "EXTERNAL_PLUGIN"
    sdk_version: str | None = None
    sdk_origin: str | None = None
    calls: int = 0
    samples: int = 0
    failures: int = 0
    ledger: SALedger | None = None
    ledger_category: str = "diagnostic_recovery"
    ledger_run_id: str | None = None

    def __post_init__(self) -> None:
        self.config.validate()
        if not self.identity:
            raise SAError("SA adapter must declare a solver identity")
        if self.ledger is not None and not self.ledger_run_id:
            raise SAError("A persistent ledger requires ledger_run_id")

    @property
    def solver_classification(self) -> str:
        """Explicit identity for real SDK / external plugin / in-memory mock."""
        if self.identity == "KAIWU_SA_EXTERNAL_PLUGIN":
            return "EXTERNAL_PLUGIN"
        if self.sdk_origin:
            return "REAL_KAIWU_SDK"
        return "MOCK_OR_IN_MEMORY_KAIWU_MODULE"

    def solve(self, J: np.ndarray, *, seed: int, call_index: int,
              context: dict | None = None) -> np.ndarray:
        """Invoke an external SA once; output must be ``[samples_per_call, 37]`` spins."""
        J = np.asarray(J, dtype=np.float64)
        if J.shape != (self.config.n_spins, self.config.n_spins):
            raise SAError(f"J shape must be [{self.config.n_spins},{self.config.n_spins}]")
        attempt = None
        if self.ledger is not None:
            attempt = self.ledger.reserve(
                category=self.ledger_category,
                run_id=str(self.ledger_run_id),
                context={
                    "seed": int(seed), "call_index": int(call_index),
                    **(context or {}),
                },
            )
        self.calls += 1
        t0 = time.monotonic()
        try:
            out = self.solve_callable(J, seed=int(seed), call_index=int(call_index))
            if isinstance(out, tuple):
                out = out[0]
            spins = np.asarray(out)
            if spins.shape != (self.config.samples_per_call, self.config.n_spins):
                raise SAError(
                    f"SA output shape {spins.shape}, expected "
                    f"[{self.config.samples_per_call},{self.config.n_spins}]"
                )
            if not np.all(np.isin(spins, [-1, 1])):
                raise SAError("SA output is not ±1 spins")
        except Exception as exc:  # noqa: BLE001 - preserve the original failure, never silently fall back
            self.failures += 1
            if attempt is not None:
                self.ledger.finish(
                    attempt, ok=False, samples=0,
                    wall_seconds=time.monotonic() - t0,
                    error=f"{type(exc).__name__}: {str(exc)[:600]}",
                )
            raise SAError(f"SA call failed: {exc}") from exc
        dt = time.monotonic() - t0
        self.samples += int(spins.shape[0])
        if attempt is not None:
            self.ledger.finish(
                attempt, ok=True, samples=int(spins.shape[0]),
                wall_seconds=float(dt),
                meta={"J_sha256": _sha256_array(J), "identity": self.identity},
            )
        return spins.astype(np.float64)

    def sample_condition(
        self,
        model,
        condition,
        *,
        seed: int = 42,
        gpu: str | None = None,
        training_seed: int | None = None,
        inference_seed: int | None = None,
        origin: int | None = None,
    ) -> dict:
        """Run 64 SA calls for a single condition and return 2048 visible joint samples.

        Returned fields:

        * ``bits`` / ``visible_bits``: ``[2048,28]`` visible Gray bits;
        * ``joint_bits``: ``[2048,36]`` visible+hidden bits, for joint diagnostics only;
        * ``hidden_bits``: ``[2048,8]``.

        Visible and joint samples are named separately so the forecasting layer
        always consumes the 28 visible bits.
        """
        if self.config.purpose != "inference":
            raise SAError("sample_condition requires an inference-purpose SA config")
        self.config.validate()
        problem = IsingProblem.from_model(model, condition, seed=seed)
        from ..io import sha256_array

        j_sha = sha256_array(problem.J)
        bits_all = []
        j_hashes = []
        seeds = []
        for call in range(self.config.calls_per_origin):
            if gpu is not None and training_seed is not None and origin is not None:
                iseed = int(inference_seed) if inference_seed is not None else int(seed)
                call_seed = sdk_seed(gpu, int(training_seed), iseed, int(origin), call)
                basis = "C5DD_FROZEN_SDK_SEED"
            else:
                call_seed = _derive_seed(seed, call)
                basis = "EXTERNAL_BASE_SEED_NOT_FROZEN"
            seeds.append(int(call_seed))
            context = {
                "gpu": gpu,
                "origin": int(origin) if origin is not None else None,
                "training_seed": int(training_seed) if training_seed is not None else None,
                "inference_seed": int(inference_seed) if inference_seed is not None else None,
                "J_sha256": j_sha,
            }
            spins = self.solve(
                problem.J, seed=int(call_seed), call_index=call, context=context,
            )
            vis, hid, aux = decode_spins(spins)
            if not np.all(aux == 1):
                raise SAError("Auxiliary spin is not fixed at +1")
            bits_all.append(np.concatenate([vis, hid], axis=1))
            j_hashes.append(j_sha)
        joint_bits = np.concatenate(bits_all, axis=0).astype(np.float64)
        return {
            "bits": joint_bits[:, :28],
            "visible_bits": joint_bits[:, :28],
            "joint_bits": joint_bits,
            "hidden_bits": joint_bits[:, 28:],
            "meta": {
                "algorithm": self.identity,
                "backend_name": self.backend_name,
                "sdk_version": self.sdk_version,
                "solver_classification": self.solver_classification,
                "sdk_module_origin": self.sdk_origin,
                "config": {
                    "initial_temperature": self.config.initial_temperature,
                    "alpha": self.config.alpha,
                    "cutoff_temperature": self.config.cutoff_temperature,
                    "iterations_per_t": self.config.iterations_per_t,
                    "size_limit": self.config.size_limit,
                    "process_num": self.config.process_num,
                    "executed_temperatures": list(self.config.executed_temperatures),
                    "effective_target_temperature": self.config.effective_target_temperature,
                    "n_spins": self.config.n_spins,
                    "samples_per_call": self.config.samples_per_call,
                    "calls_per_origin": self.config.calls_per_origin,
                    "retain_duplicates": True,
                    "no_deduplication": True,
                    "no_energy_filtering": True,
                },
                "calls": self.calls,
                "samples": self.samples,
                "failures": self.failures,
                "j_sha256_unique": sorted(set(j_hashes)),
                "seed": int(seed),
                "seed_basis": basis,
                "call_seeds": seeds,
                "n_visible": 28,
                "n_joint": 36,
                "n_spins_total": 37,
            },
        }


def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(a).tobytes(order="C")
    ).hexdigest()


def _derive_seed(seed: int, call_index: int) -> int:
    """Deterministically derive the seed for each call; does not rely on Python's randomized hash.

    Used only when the caller does not supply the full frozen context, and marked
    ``EXTERNAL_BASE_SEED_NOT_FROZEN`` in the metadata.
    """
    return int((int(seed) * 1_000_003 + int(call_index) * 104729 + 20261211) % (2**31 - 1))


def build_problem(model, condition, *, seed: int = 0) -> IsingProblem:
    """Convenience entry point: build an Ising problem from the model's conditional fields."""
    return IsingProblem.from_model(model, condition, seed=seed)


def ising_matrix(model, condition) -> np.ndarray:
    """Convenience entry point: return only the Ising matrix."""
    c = np.asarray(condition, dtype=np.float64).reshape(1, -1)
    a_eff, b_eff = model.effective_fields(c)
    return build_ising(a_eff[0], b_eff[0], model.quadratic_coef)
