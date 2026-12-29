"""Conditional block Gibbs, seed derivation, and KPP/Kaiwu sampler access.

KPP's binary ``RestrictedBoltzmannMachine`` does not provide a block-Gibbs
sampler for a conditioned model, and the full ``BoltzmannMachine`` Gibbs
method updates single nodes without accepting an external continuous
condition. This module therefore owns the single conditional block-Gibbs
implementation shared by training and prediction.

For external Ising solving, KPP's ``conditioned_rbm()`` folds and detaches a
condition into a parent ``RestrictedBoltzmannMachine``; its inherited
``sample(sampler)`` method builds the Ising matrix, calls
``sampler.solve(matrix)``, and performs auxiliary-spin gauge decoding. The SA
backend constructs Kaiwu SDK 1.4.4's official
``kaiwu.sampler.SimulatedAnnealingSampler`` directly with the configured
frozen single-call parameters and explicit per-call seed, then passes it to
KPP's ``sample(sampler)`` path. KPP owns Ising construction, the solve call,
and gauge decoding; this module only validates decoded output and sample
counts. Missing optional solver dependencies raise an explicit error when
SA/CIM is selected and never fall back to Gibbs.
"""

from __future__ import annotations

import hashlib
import importlib.metadata

import numpy as np
import torch

from .config import SAConfig

try:
    from kaiwu.sampler import SimulatedAnnealingSampler
except Exception as exc:  # noqa: BLE001 - optional SDK availability is reported on use
    SimulatedAnnealingSampler = None
    _SA_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    _SA_IMPORT_ERROR = None

try:
    import kaiwu as _kaiwu
    from kaiwu.cim import CIMOptimizer
    from kaiwu.torch_plugin._kaiwu_compat import PrecisionReducer
except Exception as exc:  # noqa: BLE001 - optional SDK availability is reported on use
    _kaiwu = None
    CIMOptimizer = None
    PrecisionReducer = None
    _CIM_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    _CIM_IMPORT_ERROR = None

# Seed namespace strings are part of the documented seed-derivation contract;
# changing them would change every derived Gibbs/SA seed. C5DD is used for
# prediction seeds, and the training namespace prefixes SA training seeds.
C5DD_SEED_NAMESPACE = "C5DD"
SA_TRAINING_SEED_NAMESPACE = (
    "P2_C5_D_B_SA_TRAINING_IMPLEMENTATION_AND_FIRST_BENCHMARK"
)
# Kaiwu SDK version whose official SA sampler signature is targeted.
KAIWU_EXPECTED_VERSION = "1.4.4"


class SamplingError(RuntimeError):
    """Invalid sampling configuration, SDK state, or sampler output."""


def sa_training_seed(
    gpu: str,
    strategy: str,
    training_seed: int,
    step: int,
    condition_index: int,
) -> int:
    """Derive the 32-bit seed for one SA training call.

    The deterministic rule is
    ``sha256(namespace|gpu|strategy|T|step|condition_index|SA256_N32)[:16] & 0xFFFFFFFF``,
    where the namespace is ``SA_TRAINING_SEED_NAMESPACE`` and ``step`` is the
    1-based global update number (not reset per epoch).

    Args:
        gpu (str): Canonical GPU stream name, e.g. ``"A100-P00"``.
        strategy (str): Training strategy name, normally
            ``"SA256_N32_VISIBLE_RB"``.
        training_seed (int): Training seed ``T``.
        step (int): 1-based global training update step.
        condition_index (int): Zero-based condition index within the batch.

    Returns:
        int: Unsigned 32-bit seed for ``SimulatedAnnealingSampler(rand_seed=...)``.
    """
    text = "|".join(
        str(item)
        for item in (
            SA_TRAINING_SEED_NAMESPACE,
            gpu,
            strategy,
            int(training_seed),
            int(step),
            int(condition_index),
            "SA256_N32",
        )
    )
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16) & 0xFFFFFFFF


def sdk_seed(
    gpu: str,
    training_seed: int,
    inference_seed: int,
    origin: int,
    call_index: int,
) -> int:
    """Derive the SA prediction call seed for one origin and call.

    Hash input text is
    ``C5DD|SDK|SA|<gpu>|T<training_seed>|I<inference_seed>|O<origin>|C<call_index>``;
    the first four SHA-256 bytes are interpreted in big-endian order modulo
    ``2**31 - 1``. Call seeds are derived independently for each prediction
    call so parallel calls do not depend on execution order.

    Args:
        gpu (str): Canonical GPU stream name.
        training_seed (int): Training seed ``T`` identifying the model.
        inference_seed (int): Inference seed ``I``.
        origin (int): Origin hour index ``O``.
        call_index (int): Zero-based SA call index ``C`` within the origin.

    Returns:
        int: Seed in ``[0, 2**31 - 2]`` for the SDK sampler.
    """
    text = (
        f"{C5DD_SEED_NAMESPACE}|SDK|SA|{gpu}|T{int(training_seed)}|"
        f"I{int(inference_seed)}|O{int(origin)}|C{int(call_index)}"
    )
    digest = hashlib.sha256(text.encode("utf-8")).digest()[:4]
    return int.from_bytes(digest, "big") % (2**31 - 1)


def gibbs_seed(
    gpu: str,
    training_seed: int,
    inference_seed: int,
    origin: int,
) -> int:
    """Derive the Gibbs prediction chain seed for one origin.

    Hash input text is
    ``C5DD|GIBBS|<gpu>|T<training_seed>|I<inference_seed>|O<origin>|CHAIN_BLOCK``;
    the first four SHA-256 bytes are interpreted big-endian modulo
    ``2**31 - 1``. One seed initializes all chains for that origin.

    Args:
        gpu (str): Canonical GPU stream name.
        training_seed (int): Training seed ``T``.
        inference_seed (int): Inference seed ``I``.
        origin (int): Origin hour index ``O``.

    Returns:
        int: Seed in ``[0, 2**31 - 2]`` for the Gibbs prediction generator.
    """
    text = (
        f"{C5DD_SEED_NAMESPACE}|GIBBS|{gpu}|T{int(training_seed)}|"
        f"I{int(inference_seed)}|O{int(origin)}|CHAIN_BLOCK"
    )
    digest = hashlib.sha256(text.encode("utf-8")).digest()[:4]
    return int.from_bytes(digest, "big") % (2**31 - 1)


def fallback_sa_call_seed(seed: int, call_index: int) -> int:
    """Derive a deterministic fallback seed when full origin context is absent.

    This arithmetic fallback is used only when GPU/training-seed/origin
    context is not supplied (for direct API calls); callers should mark the
    result metadata as ``EXTERNAL_BASE_SEED_NOT_FROZEN`` instead of claiming
    origin-derived seed parity.

    Args:
        seed (int): Base seed.
        call_index (int): Zero-based call index.

    Returns:
        int: Deterministic seed in ``[0, 2**31 - 2]``.
    """
    return int((int(seed) * 1_000_003 + int(call_index) * 104_729 + 20_261_211) % (2**31 - 1))


def _kaiwu_version() -> str | None:
    """Return the installed Kaiwu distribution version, or None if unavailable."""
    try:
        return importlib.metadata.version("kaiwu")
    except Exception:  # noqa: BLE001 - optional metadata probe
        return None


def sa_environment() -> dict:
    """Return read-only SA SDK metadata without constructing a solver.

    Importing the module and calling this function neither creates an SDK
    sampler nor performs a license check or remote task call.

    Returns:
        dict: Installed ``kaiwu`` version, expected version, sampler
        availability flag, sampler class name/module, import error text if the
        optional import failed, and ``license_probe="not_attempted"``.
    """
    sampler = SimulatedAnnealingSampler
    return {
        "sdk_version": _kaiwu_version(),
        "expected_sdk_version": KAIWU_EXPECTED_VERSION,
        "sampler_available": sampler is not None,
        "sampler_class": None if sampler is None else getattr(sampler, "__name__", str(sampler)),
        "sampler_module": None if sampler is None else getattr(sampler, "__module__", None),
        "import_error": _SA_IMPORT_ERROR,
        "license_probe": "not_attempted",
    }


def make_generator(seed: int, device=None) -> torch.Generator:
    """Create a seeded PyTorch generator on ``device`` (CPU by default).

    Args:
        seed (int): Non-negative generator seed.
        device (torch.device | str, optional): Generator device; defaults to
            ``"cpu"`` when omitted.

    Returns:
        torch.Generator: Generator initialized with ``manual_seed(seed)``.

    Raises:
        SamplingError: If ``seed`` is negative or boolean.
    """
    if isinstance(seed, bool) or int(seed) < 0:
        raise SamplingError("seed must be a non-negative integer")
    generator = torch.Generator(device=device or "cpu")
    generator.manual_seed(int(seed))
    return generator


def _bernoulli(probability: torch.Tensor, generator=None) -> torch.Tensor:
    """Draw Bernoulli 0/1 samples using ``probability > uniform``.

    A uniform sample in ``[0,1)`` is compared elementwise with ``probability``;
    the output keeps the probability dtype and shape. Passing the same
    generator reproduces the draw order; no samples are dropped.
    """
    if generator is None:
        uniform = torch.rand_like(probability)
    else:
        uniform = torch.rand(
            probability.shape,
            generator=generator,
            device=probability.device,
            dtype=probability.dtype,
        )
    return (probability > uniform).to(probability.dtype)


def gibbs_step(model, visible: torch.Tensor, condition, generator=None):
    """Perform one full-block conditional Gibbs transition ``v -> h -> v'``.

    The hidden block is sampled first from ``p(h=1|v,c)``, then the visible
    block from ``p(v=1|h,c)``; all rows in the batch advance independently.
    Computation runs under ``torch.no_grad()`` because sampling updates are
    not differentiated.

    Args:
        model (ConditionalRBM): Conditional RBM with ``hidden_prob`` and
            ``visible_prob`` methods.
        visible (torch.Tensor): Visible bits ``[B,V]``.
        condition (torch.Tensor | array-like): Condition input broadcast to
            the visible batch.
        generator (torch.Generator, optional): Seeded RNG.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: New visible samples with shape
        ``[B,V]`` and hidden samples with shape ``[B,H]``, both 0/1 values.

    Raises:
        ValueError: If visible shape is invalid.
    """
    if visible.ndim != 2 or visible.shape[1] != model.num_visible:
        raise ValueError(
            f"visible must have shape [B,{model.num_visible}], got {tuple(visible.shape)}"
        )
    c = model._prepare_condition(condition, visible.shape[0])
    with torch.no_grad():
        # Block Gibbs: sample h | v, c then v' | h, c. Order matters for RNG
        # reproducibility; both draws share the supplied generator.
        hidden_probability = model.hidden_prob(visible, c)
        hidden = _bernoulli(hidden_probability, generator)
        visible_probability = model.visible_prob(hidden, c)
        new_visible = _bernoulli(visible_probability, generator)
    return new_visible, hidden


def gibbs_cd_k(
    model,
    visible: torch.Tensor,
    condition,
    k: int,
    generator=None,
) -> torch.Tensor:
    """Run ``k`` conditional Gibbs transitions from data-visible states.

    This is the CD-k negative-phase sampler used by Gibbs training: start from
    the data batch's visible bits, apply ``k`` block transitions with paired
    conditions, and return only the final visible state.

    Args:
        model (ConditionalRBM): Conditional RBM.
        visible (torch.Tensor): Starting visible bits ``[B,V]``.
        condition (torch.Tensor | array-like): Conditions paired with rows.
        k (int): Number of Gibbs transitions; must be at least 1.
        generator (torch.Generator, optional): Seeded RNG.

    Returns:
        torch.Tensor: Final visible bits after ``k`` transitions, ``[B,V]``.

    Raises:
        ValueError: If ``k`` is not positive.
    """
    if isinstance(k, bool) or int(k) < 1:
        raise ValueError("CD-k requires k >= 1")
    current = visible
    for _ in range(int(k)):
        current, _ = gibbs_step(model, current, condition, generator)
    return current


def sample_gibbs(
    model,
    condition,
    *,
    n_chains: int = 32,
    n_samples: int = 64,
    burn_in: int = 200,
    thinning: int = 10,
    generator: torch.Generator | None = None,
    initial_visible: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draw conditional Gibbs samples for one condition.

    All chains start from uniform random 0/1 visible states unless
    ``initial_visible`` is supplied. The sampler runs
    ``burn_in + n_samples * thinning`` block transitions and records a state
    after every ``thinning`` steps following burn-in, giving shape
    ``[n_chains, n_samples, V]``. Duplicate states are retained (no draining or
    energy filtering) and no future target information is used.

    Args:
        model (ConditionalRBM): Conditional RBM.
        condition (torch.Tensor | array-like): One condition vector ``[C]`` or
            ``[1,C]``.
        n_chains (int): Number of parallel chains.
        n_samples (int): Number of retained draws per chain.
        burn_in (int): Non-negative number of discarded transitions.
        thinning (int): Positive thinning interval between retained draws.
        generator (torch.Generator, optional): Seeded RNG.
        initial_visible (torch.Tensor, optional): Optional initial visible
            states with shape ``[n_chains, V]``.

    Returns:
        torch.Tensor: Retained samples with shape
        ``[n_chains, n_samples, V]`` and model dtype (0/1 visible bits).

    Raises:
        ValueError: If counts, burn-in, thinning, condition, or initial states
            are invalid.
    """
    for name, value in (("n_chains", n_chains), ("n_samples", n_samples), ("thinning", thinning)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(burn_in, bool) or not isinstance(burn_in, int) or burn_in < 0:
        raise ValueError("burn_in must be non-negative")
    c = model._prepare_condition(condition)
    if c.shape[0] != 1:
        raise ValueError("sample_gibbs expects one condition row")
    dtype = model.linear_bias.dtype
    device = model.linear_bias.device
    # Each chain is initialized independently from Uniform[0,1) < 0.5; this
    # avoids initialization bias without reading target/future observations.
    if initial_visible is None:
        if generator is None:
            uniform = torch.rand(
                (int(n_chains), model.num_visible), device=device, dtype=dtype
            )
        else:
            uniform = torch.rand(
                (int(n_chains), model.num_visible),
                generator=generator,
                device=device,
                dtype=dtype,
            )
        visible = (uniform < 0.5).to(dtype)
    else:
        visible = torch.as_tensor(
            initial_visible, device=device, dtype=dtype
        ).clone()
        if tuple(visible.shape) != (int(n_chains), model.num_visible):
            raise ValueError(
                f"initial_visible must have shape ({n_chains}, {model.num_visible})"
            )

    samples = torch.empty(
        (int(n_chains), int(n_samples), model.num_visible),
        device=device,
        dtype=dtype,
    )
    # Run burn-in, then retain every thinning-th block transition.
    total_steps = int(burn_in) + int(n_samples) * int(thinning)
    sample_index = 0
    for step in range(total_steps):
        visible, _ = gibbs_step(model, visible, c, generator)
        if step >= int(burn_in) and (step - int(burn_in)) % int(thinning) == 0:
            samples[:, sample_index, :] = visible
            sample_index += 1
    if sample_index != int(n_samples):
        raise RuntimeError("internal sampling budget accounting error")
    return samples


def sample_with_kpp_sampler(model, condition, sampler) -> torch.Tensor:
    """Sample a conditioned model through KPP Ising construction and decoding.

    ``model.conditioned_rbm(condition)`` folds the condition into a detachable
    KPP ``RestrictedBoltzmannMachine``, then KPP's inherited ``sample(sampler)``
    builds the 37x37 Ising matrix, calls ``sampler.solve(matrix)``, and decodes
    returned spins using KPP's auxiliary-spin (gauge-equivalent) convention.
    KPP's decoder accepts both ``aux=+1`` and globally flipped ``aux=-1`` spin
    rows. Raw SDK output shape/value rules belong to the official sampler; this
    wrapper validates the decoded KPP result and preserves row order and
    duplicate rows.

    Args:
        model (ConditionalRBM): Conditional RBM.
        condition (torch.Tensor | array-like): One condition vector ``[C]`` or
            ``[1,C]``.
        sampler (object): Object implementing KPP's ``solve(matrix)`` contract
            (for example the official Kaiwu ``SimulatedAnnealingSampler`` or a
            CIM solver).

    Returns:
        torch.Tensor: Decoded binary states with shape ``[n_samples, V+H]``;
        the first ``V`` columns are visible bits.

    Raises:
        SamplingError: If the sampler lacks a callable ``solve``, returns a
            wrong shape or non-binary/non-finite states, or KPP raises.
    """
    if not callable(getattr(sampler, "solve", None)):
        raise SamplingError("sampler must provide a callable solve(ising_matrix) method")
    try:
        # KPP owns condition folding, Ising conversion, solve invocation, and
        # gauge decoding; this wrapper only validates the decoded output.
        folded = model.conditioned_rbm(condition)
        samples = folded.sample(sampler)
    except SamplingError:
        raise
    except Exception as exc:  # noqa: BLE001 - preserve explicit KPP/sampler failure
        raise SamplingError(f"KPP sampler call failed: {exc}") from exc
    if not torch.is_tensor(samples):
        samples = torch.as_tensor(samples)
    if samples.ndim != 2 or samples.shape[1] != model.num_nodes:
        raise SamplingError(
            "sampler result must have shape "
            f"[n_samples, {model.num_nodes}], got {tuple(samples.shape)}"
        )
    if not torch.isfinite(samples).all():
        raise SamplingError("sampler returned non-finite states")
    if not torch.all((samples == 0) | (samples == 1)):
        raise SamplingError("sampler returned states outside {0, 1}")
    return samples


def sample_sa_once(
    model,
    condition,
    *,
    sa_config: SAConfig | None = None,
    seed: int,
    call_index: int = 0,
) -> tuple[torch.Tensor, dict]:
    """Run one KPP-mediated SA call for one condition.

    Constructs a fresh official Kaiwu SDK 1.4.4
    ``kaiwu.sampler.SimulatedAnnealingSampler`` with the frozen single-call
    parameters and explicit per-call ``rand_seed``, then passes it to
    :func:`sample_with_kpp_sampler`. KPP folds the condition, builds the
    native Ising matrix, invokes ``sampler.solve(ising_matrix)`` (using the
    SDK defaults ``negtail_flip=True`` and ``sort_solutions=False``), and
    decodes returned spins. No Gibbs fallback or best-energy filtering occurs;
    decoded row order and duplicate rows are preserved.

    Args:
        model (ConditionalRBM): Conditional RBM.
        condition (torch.Tensor | array-like): One condition vector ``[C]`` or
            ``[1,C]``.
        sa_config (SAConfig, optional): SA settings; defaults to ``SAConfig()``.
        seed (int): Explicit non-negative per-call SDK seed.
        call_index (int): Zero-based call index for metadata.

    Returns:
        tuple[torch.Tensor, dict]: Decoded binary states ``[32,V+H]`` (visible
        bits first) and call metadata with ``seed``, ``call_index``, actual
        SDK ``calls``, returned ``samples``, ``failures``,
        ``samples_per_call``, and ``sdk_environment``.

    Raises:
        SamplingError: If the seed/call index is invalid, the SDK is
            unavailable or construction/solve fails, or the decoded result
            violates shape/value/sample-count requirements.
    """
    if isinstance(seed, bool) or int(seed) < 0:
        raise SamplingError("SA seed must be a non-negative integer")
    if isinstance(call_index, bool) or int(call_index) < 0:
        raise SamplingError("call_index must be a non-negative integer")
    if SimulatedAnnealingSampler is None:
        detail = f" ({_SA_IMPORT_ERROR})" if _SA_IMPORT_ERROR else ""
        raise SamplingError(
            "Kaiwu SimulatedAnnealingSampler is unavailable; install "
            f"kaiwu=={KAIWU_EXPECTED_VERSION} to use the SA backend{detail}. "
            "No Gibbs fallback is performed."
        )
    cfg = sa_config or SAConfig()
    try:
        # Construct a fresh official SDK sampler per call so explicit rand_seed
        # controls that solve and no state leaks across calls.
        sampler = SimulatedAnnealingSampler(
            initial_temperature=float(cfg.initial_temperature),
            alpha=float(cfg.alpha),
            cutoff_temperature=float(cfg.cutoff_temperature),
            iterations_per_t=int(cfg.iterations_per_t),
            size_limit=int(cfg.size_limit),
            flag_evolution_history=bool(cfg.flag_evolution_history),
            verbose=bool(cfg.verbose),
            rand_seed=int(seed),
            process_num=int(cfg.process_num),
        )
    except Exception as exc:  # noqa: BLE001 - preserve explicit SDK failure
        raise SamplingError(f"Kaiwu SA call failed: {exc}") from exc
    try:
        # KPP owns condition folding, Ising construction, solve invocation, and
        # gauge decoding; the wrapper validates the decoded output.
        states = sample_with_kpp_sampler(model, condition, sampler)
    except SamplingError as exc:
        raise SamplingError(f"Kaiwu SA call failed: {exc}") from exc
    expected_samples = int(cfg.samples_per_call)
    if int(states.shape[0]) != expected_samples:
        raise SamplingError(
            f"Kaiwu SA returned {int(states.shape[0])} samples, "
            f"expected {expected_samples}"
        )
    meta = {
        "seed": int(seed),
        "call_index": int(call_index),
        "calls": 1,
        "samples": int(states.shape[0]),
        "failures": 0,
        "samples_per_call": expected_samples,
        "sdk_environment": sa_environment(),
    }
    return states, meta


def build_cim_sampler(**kwargs):
    """Build an optional Kaiwu CIM solver for explicit KPP sampling.

    This is an explicit, opt-in boundary: the function never constructs a
    solver at import time and is not called by the demo or tests. The caller
    is responsible for an authorized account/project and any remote task
    configuration. Missing CIM dependencies or a missing ``task_name`` raise
    :class:`SamplingError` without falling back to Gibbs.

    Args:
        **kwargs: Keyword arguments forwarded to ``kaiwu.cim.CIMOptimizer``.
            ``task_name`` is required and non-empty. Wrapper-only ``save_dir``
            sets Kaiwu's ``CheckpointManager.save_dir``; wrapper-only
            ``precision`` optionally wraps the solver with KPP's
            ``PrecisionReducer``.

    Returns:
        object: Configured CIM solver implementing ``solve(ising_matrix)`` for
        use with :func:`sample_with_kpp_sampler`.

    Raises:
        SamplingError: If the optional CIM dependency is unavailable, the
            required ``task_name`` is missing/empty, or wrapper-only options
            cannot be applied.
    """
    if CIMOptimizer is None:
        detail = f" ({_CIM_IMPORT_ERROR})" if _CIM_IMPORT_ERROR else ""
        raise SamplingError(
            "Kaiwu CIMOptimizer is unavailable; install an authorized Kaiwu SDK "
            f"build to use CIM{detail}. No Gibbs fallback is performed."
        )
    # Pop wrapper-only options before forwarding the remaining SDK kwargs.
    options = dict(kwargs)
    task_name = options.get("task_name")
    if not isinstance(task_name, str) or not task_name.strip():
        raise SamplingError("CIM sampler requires a non-empty task_name=...")
    save_dir = options.pop("save_dir", None)
    precision = options.pop("precision", None)
    if save_dir is not None:
        if _kaiwu is None:
            raise SamplingError("Kaiwu package is unavailable for save_dir configuration")
        _kaiwu.common.CheckpointManager.save_dir = str(save_dir)
    sampler = CIMOptimizer(**options)
    if precision is not None:
        if PrecisionReducer is None:
            raise SamplingError("KPP PrecisionReducer is unavailable for CIM precision wrapping")
        sampler = PrecisionReducer(sampler, precision=int(precision))
    return sampler
