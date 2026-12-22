"""Conditional block Gibbs and optional KPP/Kaiwu sampler access.

KPP's binary ``RestrictedBoltzmannMachine`` does not provide a block-Gibbs
sampler for a conditioned model, and the full ``BoltzmannMachine`` Gibbs
method updates single nodes and cannot take an external continuous condition.
This module is therefore the single conditional-Gibbs implementation shared by
training and forecasting. External Ising solving is delegated to KPP's
``conditioned_rbm().sample(sampler)`` contract. The default path does not
instantiate or call a solver; ``build_kaiwu_sampler`` imports solver classes
only when called explicitly. Normal KPP package import may still load
available Kaiwu modules through Kaiwu's package initialization.
"""

from __future__ import annotations

import torch


def make_generator(seed: int, device=None) -> torch.Generator:
    """Create a seeded PyTorch generator on ``device`` (CPU by default)."""
    generator = torch.Generator(device=device or "cpu")
    generator.manual_seed(int(seed))
    return generator


def _bernoulli(probability: torch.Tensor, generator=None) -> torch.Tensor:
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
    """One full-block conditional Gibbs transition ``v -> h -> v'``.

    Returns ``(new_visible, hidden_sample)``. Both samples are 0/1 tensors.
    A block update is exact because the RBM is bipartite and all visible bits
    are conditionally independent given the hidden layer (and vice versa).
    """
    c = model._prepare_condition(condition, visible.shape[0])
    with torch.no_grad():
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
    """Run k Gibbs transitions from data-visible states and return final visible."""
    if int(k) < 1:
        raise ValueError("CD-k requires k >= 1")
    current = visible
    for _ in range(int(k)):
        current, _ = gibbs_step(model, current, condition, generator)
    return current


def sample_gibbs(
    model,
    condition,
    *,
    n_chains: int = 16,
    n_samples: int = 8,
    burn_in: int = 40,
    thinning: int = 4,
    generator=None,
    initial_visible: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draw conditional Gibbs samples for one condition.

    Returns a tensor ``[n_chains, n_samples, num_visible]``. Chains are
    initialized with uniform 0/1 visible states and retain every thinned draw;
    no future target information is used.
    """
    if int(n_chains) < 1 or int(n_samples) < 1:
        raise ValueError("n_chains and n_samples must be positive")
    if int(burn_in) < 0:
        raise ValueError("burn_in must be non-negative")
    if int(thinning) < 1:
        raise ValueError("thinning must be positive")
    c = model._prepare_condition(condition)
    if c.shape[0] != 1:
        raise ValueError("sample_gibbs expects one condition row")
    dtype = model.linear_bias.dtype
    device = model.linear_bias.device
    if initial_visible is None:
        if generator is None:
            uniform = torch.rand((int(n_chains), model.num_visible), device=device, dtype=dtype)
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
    """Sample a conditioned model through KPP ``get_ising_matrix``/``sample``.

    One condition is folded into an effective KPP RBM; KPP builds the Ising
    matrix, calls ``sampler.solve(matrix)`` and decodes the auxiliary spin
    gauge. Returns the full binary state tensor ``[n_samples, V+H]`` (the
    first ``num_visible`` columns are visible bits). ``sampler`` is anything
    implementing KPP's ``solve(matrix)`` contract, such as a Kaiwu optimizer;
    passing it is an explicit external solver action.
    """
    folded = model.conditioned_rbm(condition)
    samples = folded.sample(sampler)
    if not torch.is_tensor(samples):
        samples = torch.as_tensor(samples)
    if samples.ndim != 2 or samples.shape[1] != model.num_nodes:
        raise ValueError(
            "sampler result must have shape "
            f"[n_samples, {model.num_nodes}], got {tuple(samples.shape)}"
        )
    if not torch.isfinite(samples).all():
        raise ValueError("sampler returned non-finite states")
    if not torch.all((samples == 0) | (samples == 1)):
        raise ValueError("sampler returned states outside {0, 1}")
    return samples


def build_kaiwu_sampler(kind: str, **kwargs):
    """Build a Kaiwu sampler for explicit use with KPP's ``sample``.

    Supported ``kind`` values are ``"sa"`` (Kaiwu simulated annealing) and
    ``"cim"`` (Kaiwu CIM). For CIM, ``task_name`` is required by
    ``CIMOptimizer``; ``wait``, ``interval``, ``project_no``, ``task_mode``
    and ``sample_number`` are forwarded to it. ``save_dir`` sets Kaiwu's
    checkpoint cache directory and ``precision`` optionally wraps the solver
    with KPP's ``PrecisionReducer``. This helper does not request a license
    or submit a task; constructing/calling a remote CIM optimizer requires
    the user's authorized SDK configuration.
    """
    name = str(kind).lower()
    if name == "sa":
        from kaiwu.classical import SimulatedAnnealingOptimizer

        return SimulatedAnnealingOptimizer(**kwargs)

    if name == "cim":
        options = dict(kwargs)
        task_name = options.get("task_name")
        if not isinstance(task_name, str) or not task_name.strip():
            raise ValueError("CIM sampler requires a non-empty task_name=...")
        import kaiwu as kw
        from kaiwu.cim import CIMOptimizer

        save_dir = options.pop("save_dir", None)
        precision = options.pop("precision", None)
        if save_dir is not None:
            kw.common.CheckpointManager.save_dir = str(save_dir)
        sampler = CIMOptimizer(**options)
        if precision is not None:
            from kaiwu.torch_plugin._kaiwu_compat import PrecisionReducer

            sampler = PrecisionReducer(sampler, precision=int(precision))
        return sampler

    raise ValueError(f"Unknown Kaiwu sampler kind: {kind!r}; expected 'sa' or 'cim'")
