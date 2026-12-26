"""Gibbs CD-k and SA Visible-RB training with KPP objective and PyTorch SGD.

Both backends share the same training loop and conditional energy objective
``mean(E_positive) - mean(E_negative)`` with plain ``torch.optim.SGD`` (no
momentum, weight decay, or gradient clipping). For each complete batch:

1. the **positive phase** starts from data-visible bits and forms a detached
   full state ``[v, E[h|v,c]]`` (Visible-RB);
2. the **negative phase** produces visible states either by ``k`` conditional
   block-Gibbs transitions from the data batch (CD-k) or by one official SA
   call of 32 samples per condition (SA Visible-RB);
3. negative hidden states are conditional expectations ``E[h|v_neg,c]``;
4. the KPP energy-difference objective is differentiated and SGD updates all
   model parameters in the order ``zero_grad -> objective -> backward -> step``.

Positive and negative hidden expectations are formed under ``torch.no_grad``
(Visible-RB), so autograd differentiates only the energy with respect to model
parameters and does not add a derivative through the hidden expectation
itself.

For the SA backend, each condition in a batch receives one 32-sample SA call
with a seed derived from GPU, strategy, training seed, 1-based global step,
and condition index. The ``[B,S,V]`` samples are expanded with their paired
conditions into ``[B*S,V]`` / ``[B*S,C]`` before forming the negative
Visible-RB states. This preserves per-condition sample pairing and batch
averaging when the energy-difference objective is reduced.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import sampling
from .config import (
    DEFAULT_GPU,
    GPU_PROFILES,
    SAConfig,
    TrainingConfig,
    SamplingConfig,
)
from .sampling import SamplingError


class TrainingError(RuntimeError):
    """Invalid training configuration, input, numerical state, or SDK failure."""


@torch.no_grad()
def visible_rb_state(model, visible: torch.Tensor, condition) -> torch.Tensor:
    """Return detached ``[v, E[h|v,c]]`` with conditional hidden expectation.

    Visible-RB uses the conditional hidden probability ``E[h|v,c]`` instead of
    a binary hidden draw. Because the energy is linear in hidden units, these
    expectations can be passed directly to the objective. The ``@torch.no_grad``
    decorator (and ``requires_grad=False`` to the model) detaches both visible
    and hidden columns so training gradients flow only through the energy
    calculation with respect to parameters.

    Args:
        model (ConditionalRBM): Conditional RBM.
        visible (torch.Tensor): Visible bits with shape ``[B,V]``.
        condition (torch.Tensor | array-like): Conditions broadcast to the
            visible batch.

    Returns:
        torch.Tensor: Detached full-state tensor with shape ``[B,V+H]``;
        hidden columns are conditional probabilities in ``[0,1]``, not
        Bernoulli draws.

    Raises:
        ValueError: If the condition or visible shape is invalid.
    """
    visible_tensor = torch.as_tensor(
        visible, dtype=model.linear_bias.dtype, device=model.linear_bias.device
    )
    if visible_tensor.ndim != 2 or visible_tensor.shape[1] != model.num_visible:
        raise ValueError(
            f"visible must have shape [B,{model.num_visible}], "
            f"got {tuple(visible_tensor.shape)}"
        )
    return model.get_hidden(
        visible_tensor, requires_grad=False, bernoulli=False, condition=condition
    )


def _prepare_training_tensors(model, bits, conditions) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and align bit/condition inputs for training.

    Converts both inputs to the model's dtype/device and checks matching row
    counts, visible width, condition width, finiteness, and binary 0/1 values.

    Args:
        model (ConditionalRBM): Model defining expected visible/condition
            widths, dtype, and device.
        bits (array-like | torch.Tensor): Visible bits with shape ``[N,V]``.
        conditions (array-like | torch.Tensor): Conditions ``[N,C]``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Validated ``bits`` and
        ``conditions`` tensors on the model device/dtype.

    Raises:
        TrainingError: If shapes, row count, or values are invalid.
    """
    dtype = model.linear_bias.dtype
    device = model.linear_bias.device
    raw_bits = torch.as_tensor(bits)
    raw_cond = torch.as_tensor(conditions)
    if raw_bits.ndim != 2 or raw_bits.shape[1] != model.num_visible:
        raise TrainingError(
            f"bits must have shape [N,{model.num_visible}], got {tuple(raw_bits.shape)}"
        )
    if raw_cond.ndim != 2 or tuple(raw_cond.shape) != (
        raw_bits.shape[0],
        model.condition_dim,
    ):
        raise TrainingError(
            "conditions shape must match "
            f"[N,{model.condition_dim}] for every bit row"
        )
    if raw_bits.shape[0] < 1:
        raise TrainingError("training data is empty")
    bit_tensor = raw_bits.to(device=device, dtype=dtype)
    cond_tensor = raw_cond.to(device=device, dtype=dtype)
    if not torch.isfinite(bit_tensor).all():
        raise TrainingError("bits contain non-finite values")
    if not torch.isfinite(cond_tensor).all():
        raise TrainingError("conditions contain non-finite values")
    if not torch.all((bit_tensor == 0) | (bit_tensor == 1)):
        raise TrainingError("bits must be binary 0/1 values")
    return bit_tensor, cond_tensor


def _sa_negative_visible_states(
    model,
    condition_batch: torch.Tensor,
    *,
    sa_config: SAConfig,
    gpu: str,
    strategy: str,
    training_seed: int,
    global_step: int,
) -> tuple[torch.Tensor, dict]:
    """Sample one SA call per condition and pair samples with conditions.

    For condition index ``i`` in ``[0, B)``, derives an independent seed with
    :func:`sampling.sa_training_seed` and requests one official SDK call. Each
    call returns ``[32, V+H]`` decoded binary states; only visible columns are
    kept and stacked along a new sample axis, producing ``[B, 32, V]``. Calls,
    returned sample rows, failures, and SDK environment metadata are
    accumulated for the training result.

    Args:
        model (ConditionalRBM): Current model whose folded condition defines
            each Ising matrix.
        condition_batch (torch.Tensor): Batch conditions ``[B,C]``.
        sa_config (SAConfig): Single-call SA settings (32 samples per call).
        gpu (str): Canonical GPU stream name used in seed derivation.
        strategy (str): SA strategy identifier used in seed derivation.
        training_seed (int): Training seed ``T`` used in seed derivation.
        global_step (int): 1-based global update step used in seed derivation.

    Returns:
        tuple[torch.Tensor, dict]: Visible sample tensor ``[B,32,V]`` and
        metadata with ``sa_calls``, ``sa_samples``, ``sa_failures``, and
        ``sdk_environment``.

    Raises:
        TrainingError: If no conditions exist, any call fails, or returned
            sample counts are not consistently 32 per condition.
    """
    batch_size = int(condition_batch.shape[0])
    visible_samples = []
    sa_calls = 0
    sa_samples = 0
    sa_failures = 0
    env = None
    # Each condition gets its own SDK call and deterministic seed; order is
    # batch condition order so [B,S,V] rows map back to the same B conditions.
    for condition_index in range(batch_size):
        seed = sampling.sa_training_seed(
            gpu,
            strategy,
            int(training_seed),
            int(global_step),
            int(condition_index),
        )
        try:
            states, meta = sampling.sample_sa_once(
                model,
                condition_batch[condition_index],
                sa_config=sa_config,
                seed=seed,
                call_index=condition_index,
            )
        except SamplingError as exc:
            raise TrainingError(
                f"SA training backend failed at step {global_step}, "
                f"condition {condition_index}: {exc}"
            ) from exc
        sa_calls += int(meta["calls"])
        sa_samples += int(meta["samples"])
        sa_failures += int(meta["failures"])
        env = meta.get("sdk_environment")
        # Keep all 32 visible rows per condition, including duplicate states.
        visible = states[:, : model.num_visible].detach()
        visible_samples.append(visible)
    if not visible_samples:
        raise TrainingError("SA negative phase received an empty condition batch")
    sample_count = int(visible_samples[0].shape[0])
    if sample_count != 32:
        raise TrainingError(
            f"SA training requires 32 samples per condition, got {sample_count}"
        )
    if any(int(item.shape[0]) != sample_count for item in visible_samples):
        raise TrainingError("SA training conditions returned inconsistent sample counts")
    return torch.stack(visible_samples, dim=0), {
        "sa_calls": sa_calls,
        "sa_samples": sa_samples,
        "sa_failures": sa_failures,
        "sdk_environment": env,
    }


def train_model(
    model,
    bits,
    conditions,
    config: TrainingConfig | None = None,
    *,
    sampling_config: SamplingConfig | None = None,
    gpu: str = DEFAULT_GPU,
    max_updates: int | None = None,
    generator: torch.Generator | None = None,
) -> dict:
    """Train a conditional RBM with Gibbs CD-k or SA Visible-RB phases.

    Only complete batches of size ``config.batch_size`` are used (a trailing
    partial batch is never sampled), matching the documented training
    protocol. Each epoch shuffles rows with a local NumPy generator seeded by
    ``config.seed``. For each batch, the positive phase is formed first from
    data-visible bits; the negative phase then uses either ``k`` Gibbs CD
    transitions (``backend="gibbs"``) or one 32-sample SA call per condition
    (``backend="sa"``). Hidden conditional expectations are detached in both
    phases, the conditional objective is differentiated, and plain
    ``torch.optim.SGD`` updates parameters once per batch.

    ``global_step`` for SA seed derivation is 1-based over the full unmasked
    schedule (``(epoch - 1) * steps_per_epoch + step_in_epoch + 1``) and does
    not reset if ``max_updates`` stops early.

    Args:
        model (ConditionalRBM): Model updated in place.
        bits (array-like | torch.Tensor): Binary training bits with shape
            ``[N,V]``.
        conditions (array-like | torch.Tensor): Matching condition vectors with
            shape ``[N,C]``.
        config (TrainingConfig, optional): Training backend and optimizer
            settings.
        sampling_config (SamplingConfig, optional): Provides the ``sa``
            sampler configuration when ``config.backend == "sa"``.
        gpu (str): Canonical GPU stream name used in SA training seeds.
        max_updates (int | None): Optional explicit positive cap on total
            parameter updates for bounded validation runs.
        generator (torch.Generator, optional): Optional RNG for Gibbs CD-k; a
            seeded generator is created when omitted.

    Returns:
        dict: Training metadata including backend, ``steps`` (actual parameter
        updates), ``planned_steps``, ``history`` per-epoch losses/steps, final
        loss, SA call/sample/failure counts, and optimizer/SGD conventions.
        ``epochs_completed`` counts epochs with at least one update, including
        a final partial epoch; use ``steps`` and ``history[].steps`` for the
        actual update count and per-epoch breakdown.

    Raises:
        TrainingError: If configuration, inputs, batch size, update limit, or
            numerical state is invalid; SA SDK failures are also wrapped here.
    """
    cfg = config or TrainingConfig()
    sampling_cfg = sampling_config or SamplingConfig()
    if gpu not in GPU_PROFILES:
        raise TrainingError(f"Unknown GPU stream for training seeds: {gpu!r}")
    if max_updates is not None and (
        isinstance(max_updates, bool) or not isinstance(max_updates, int) or max_updates < 1
    ):
        raise TrainingError("max_updates must be a positive integer or None")

    bit_tensor, condition_tensor = _prepare_training_tensors(model, bits, conditions)
    n_rows = int(bit_tensor.shape[0])
    batch_size = int(cfg.batch_size)
    steps_per_epoch = n_rows // batch_size
    if steps_per_epoch < 1:
        raise TrainingError(
            f"training rows {n_rows} are fewer than one complete batch of {batch_size}"
        )
    total_planned = steps_per_epoch * int(cfg.epochs)
    target_updates = total_planned if max_updates is None else min(int(max_updates), total_planned)
    dtype = model.linear_bias.dtype
    device = model.linear_bias.device
    if generator is None:
        generator = sampling.make_generator(int(cfg.seed), device=device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(cfg.learning_rate),
        momentum=0.0,
        dampening=0.0,
        weight_decay=0.0,
        nesterov=False,
    )
    order_rng = np.random.default_rng(int(cfg.seed))
    history = []
    total_updates = 0
    total_sa_calls = 0
    total_sa_samples = 0
    total_sa_failures = 0
    sdk_environment = None
    stop = False
    for epoch in range(1, int(cfg.epochs) + 1):
        if stop:
            break
        order = torch.as_tensor(
            order_rng.permutation(n_rows), dtype=torch.long, device=device
        )
        epoch_losses = []
        epoch_steps = 0
        for step_in_epoch in range(steps_per_epoch):
            if total_updates >= target_updates:
                stop = True
                break
            # Training seed derivation uses a 1-based global step.
            global_step = (epoch - 1) * steps_per_epoch + step_in_epoch + 1
            start = step_in_epoch * batch_size
            index = order[start : start + batch_size]
            v_pos = bit_tensor.index_select(0, index)
            c = condition_tensor.index_select(0, index)
            # Positive phase: data-visible bits plus detached E[h|v,c].
            s_pos = visible_rb_state(model, v_pos, c)
            if cfg.backend == "gibbs":
                # Negative phase (CD-k): k block-Gibbs transitions from the
                # data-visible batch, followed by detached E[h|v_neg,c].
                v_neg = sampling.gibbs_cd_k(
                    model, v_pos, c, int(cfg.k), generator=generator
                )
                s_neg = visible_rb_state(model, v_neg, c)
                negative_condition = c
            else:
                # Negative phase (SA): one 32-sample call per condition. The
                # resulting [B,S,V] visible samples are flattened to [B*S,V]
                # and paired with conditions expanded to [B*S,C] below.
                sa_visible, sa_meta = _sa_negative_visible_states(
                    model,
                    c,
                    sa_config=sampling_cfg.sa,
                    gpu=gpu,
                    strategy=cfg.sa_strategy,
                    training_seed=int(cfg.seed),
                    global_step=int(global_step),
                )
                total_sa_calls += int(sa_meta["sa_calls"])
                total_sa_samples += int(sa_meta["sa_samples"])
                total_sa_failures += int(sa_meta["sa_failures"])
                sdk_environment = sa_meta.get("sdk_environment")
                sample_count = int(sa_visible.shape[1])
                # [B,S,V] -> [B*S,V]; conditions expand to [B*S,C] in the same
                # order so each negative sample remains paired with its own c.
                v_neg_flat = sa_visible.reshape(
                    batch_size * sample_count, model.num_visible
                )
                negative_condition = (
                    c.unsqueeze(1)
                    .expand(-1, sample_count, -1)
                    .reshape(batch_size * sample_count, model.condition_dim)
                )
                s_neg = visible_rb_state(model, v_neg_flat, negative_condition)
            # Unified conditional objective and plain SGD order: clear grads,
            # compute mean(E_pos)-mean(E_neg), backprop, check finiteness, step.
            optimizer.zero_grad(set_to_none=True)
            loss = model.objective(s_pos, s_neg, c, negative_condition)
            if not torch.isfinite(loss):
                raise TrainingError(f"non-finite training objective at step {global_step}")
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise TrainingError(
                        f"non-finite gradient for {name} at step {global_step}"
                    )
            optimizer.step()
            value = float(loss.detach().cpu().item())
            if not math.isfinite(value):
                raise TrainingError(f"non-finite loss value at step {global_step}")
            epoch_losses.append(value)
            epoch_steps += 1
            total_updates += 1
        # Record only epochs that performed at least one update; a max_updates
        # stop can therefore leave a final partial epoch in history.
        if epoch_steps > 0:
            history.append(
                {
                    "epoch": int(epoch),
                    "steps": int(epoch_steps),
                    "loss": float(sum(epoch_losses) / len(epoch_losses)),
                }
            )
    if total_updates < 1 or not history:
        raise TrainingError("training completed without any parameter updates")
    return {
        "backend": cfg.backend,
        "steps": int(total_updates),
        "planned_steps": int(total_planned),
        "epochs_completed": len(history),
        "steps_per_epoch": int(steps_per_epoch),
        "batch_size": int(batch_size),
        "k": int(cfg.k) if cfg.backend == "gibbs" else None,
        "learning_rate": float(cfg.learning_rate),
        "optimizer": "torch.optim.SGD",
        "weight_decay": 0.0,
        "momentum": 0.0,
        "gradient_clipping": None,
        "history": history,
        "final_loss": float(history[-1]["loss"]),
        "orders_source": "LOCAL_NUMPY_RNG_SEED",
        "max_updates": max_updates,
        "sa_strategy": cfg.sa_strategy if cfg.backend == "sa" else None,
        "sa_calls": int(total_sa_calls),
        "sa_samples": int(total_sa_samples),
        "sa_failures": int(total_sa_failures),
        "sdk_environment": sdk_environment,
    }
