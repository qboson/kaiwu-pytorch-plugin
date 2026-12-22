"""CD-k training with KPP's energy-difference objective and PyTorch SGD.

The positive and negative hidden states are conditional hidden expectations
(Visible-RB) formed under ``torch.no_grad``: they are fixed sufficient
statistics, so autograd differentiates the KPP energy through parameters but
does not add a derivative of the hidden expectation itself. This preserves the
customer 1.2.3 Visible-RB update semantics while replacing the hand-written
NumPy statistics with KPP's ``objective`` and a standard PyTorch optimizer.
"""

from __future__ import annotations

import math

import torch

from . import sampling
from .config import TrainingConfig


@torch.no_grad()
def visible_rb_state(model, visible: torch.Tensor, condition) -> torch.Tensor:
    """Return detached ``[v, r(v,c)]`` with conditional hidden expectation."""
    return model.get_hidden(
        visible, requires_grad=False, bernoulli=False, condition=condition
    )


def train_cd_k(
    model,
    bits,
    conditions,
    config: TrainingConfig | None = None,
    *,
    generator: torch.Generator | None = None,
) -> dict:
    """Train one conditional RBM on synthetic Gray-bit observations.

    Each update starts from a data-visible batch, runs ``k`` conditional
    full-block Gibbs transitions to obtain negative visible states, then
    minimizes ``mean(E_pos) - mean(E_neg)`` using plain SGD. Returns a small
    JSON-friendly history dictionary; no checkpoint/audit machinery is needed.
    """
    cfg = config or TrainingConfig()
    if int(cfg.k) < 1:
        raise ValueError("CD-k requires k >= 1")
    if int(cfg.epochs) < 1 or int(cfg.batch_size) < 1:
        raise ValueError("epochs and batch_size must be positive")
    if float(cfg.learning_rate) <= 0.0:
        raise ValueError("learning_rate must be positive")

    dtype = model.linear_bias.dtype
    device = model.linear_bias.device
    bit_tensor = torch.as_tensor(bits, dtype=dtype, device=device)
    condition_tensor = torch.as_tensor(conditions, dtype=dtype, device=device)
    if bit_tensor.ndim != 2 or bit_tensor.shape[1] != model.num_visible:
        raise ValueError(
            f"bits must have shape [N,{model.num_visible}], got {tuple(bit_tensor.shape)}"
        )
    if condition_tensor.ndim != 2 or condition_tensor.shape != (
        bit_tensor.shape[0],
        model.condition_dim,
    ):
        raise ValueError(
            "conditions shape must match [N,condition_dim] for every bit row"
        )
    if bit_tensor.shape[0] < 1:
        raise ValueError("training data is empty")

    if generator is None:
        generator = sampling.make_generator(cfg.seed, device=device)
    optimizer = torch.optim.SGD(model.parameters(), lr=float(cfg.learning_rate))
    history = []
    total_steps = 0
    n_rows = bit_tensor.shape[0]
    for epoch in range(1, int(cfg.epochs) + 1):
        permutation = torch.randperm(n_rows, generator=generator, device=device)
        epoch_losses = []
        epoch_steps = 0
        for start in range(0, n_rows, int(cfg.batch_size)):
            index = permutation[start : start + int(cfg.batch_size)]
            v_pos = bit_tensor.index_select(0, index)
            c = condition_tensor.index_select(0, index)
            v_neg = sampling.gibbs_cd_k(
                model, v_pos, c, int(cfg.k), generator=generator
            )
            s_pos = visible_rb_state(model, v_pos, c)
            s_neg = visible_rb_state(model, v_neg, c)
            optimizer.zero_grad(set_to_none=True)
            loss = model.objective(s_pos, s_neg, c, c)
            loss.backward()
            optimizer.step()
            value = float(loss.detach().cpu().item())
            if not math.isfinite(value):
                raise FloatingPointError("non-finite training objective")
            epoch_losses.append(value)
            epoch_steps += 1
            total_steps += 1
        history.append(
            {
                "epoch": epoch,
                "steps": epoch_steps,
                "loss": float(sum(epoch_losses) / len(epoch_losses)),
            }
        )
    return {
        "steps": total_steps,
        "history": history,
        "final_loss": history[-1]["loss"],
    }
