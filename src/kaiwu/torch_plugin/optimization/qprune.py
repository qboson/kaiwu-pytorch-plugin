# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Structured output pruning with saliency and pairwise redundancy costs.

A binary variable selects each retained Linear neuron or Conv2d channel. Kaiwu
optimizers maximise the auxiliary-spin Ising form of the pruning objective.
Wide layers use independent, saliency-stratified subproblems. Reported energies
and redundancy always include pairs across subproblem boundaries.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from .._kaiwu_compat import qubo_matrix_to_ising_matrix
from ..usage_stats import kpp_caller_context

__all__ = ["QPruneConfig", "QPruneResult", "IsingStructuredPruner"]

logger = logging.getLogger(__name__)


def _integer(value, minimum):
    """Whether value is an integer count of at least minimum."""
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum


@dataclass
class QPruneConfig:
    """Configure the unit selection objective and its solver.

    Attributes:
        keep_ratio: Fraction to keep, rounded to the nearest integer and
            clipped to [1, width - 1].
        num_keep: Explicit retention count overriding the ratio.
        saliency_metric: l1_weight, l2_weight, activation_norm (L2 over all
            observations), or taylor_first_order (sum of absolute activation
            times loss gradient). Scores are divided by the layer maximum.
        redundancy_metric: Absolute activation_corr (Pearson correlation)
            or weight_cosine. Constant or zero-norm rows have zero similarity
            when the respective metric is undefined.
        redundancy_weight: Cost of co-selecting a redundant pair.
        cardinality_penalty: Cost per squared deviation from the budget.
        max_qubo_vars: Maximum binary variables per call, excluding the
            auxiliary Ising spin.
        enforce_exact_cardinality: Repair the best raw sample in each block.
        use_ising: Sample the QUBO. False selects the highest saliencies.
    """

    keep_ratio: float = 0.5
    num_keep: int | None = None
    saliency_metric: str = "activation_norm"
    redundancy_metric: str = "activation_corr"
    redundancy_weight: float = 0.5
    cardinality_penalty: float = 4.0
    max_qubo_vars: int = 64
    enforce_exact_cardinality: bool = True
    use_ising: bool = True

    def __post_init__(self):
        for name in ("keep_ratio", "redundancy_weight", "cardinality_penalty"):
            value = getattr(self, name)
            if (not isinstance(value, Real) or isinstance(value, bool)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be a finite nonnegative number")
            setattr(self, name, float(value))
        if not 0 < self.keep_ratio < 1:
            raise ValueError("keep_ratio must be strictly between 0 and 1")
        if self.num_keep is not None and not _integer(self.num_keep, 1):
            raise ValueError("num_keep must be a positive integer")
        if not _integer(self.max_qubo_vars, 2):
            raise ValueError("max_qubo_vars must be an integer of at least 2")
        if self.num_keep is not None:
            self.num_keep = int(self.num_keep)
        self.max_qubo_vars = int(self.max_qubo_vars)
        metrics = ("l1_weight", "l2_weight", "activation_norm", "taylor_first_order")
        if not isinstance(self.saliency_metric, str) or self.saliency_metric not in metrics:
            raise ValueError(f"saliency_metric must be one of {metrics}")
        if (not isinstance(self.redundancy_metric, str)
                or self.redundancy_metric not in ("activation_corr", "weight_cosine")):
            raise ValueError("redundancy_metric must be activation_corr or weight_cosine")
        if not all(isinstance(flag, bool) for flag in (self.enforce_exact_cardinality,
                                                       self.use_ising)):
            raise ValueError("enforce_exact_cardinality and use_ising must be booleans")


@dataclass
class QPruneResult:
    """Selection and diagnostics in original output-channel order.

    Attributes:
        layer_name: Caller-supplied layer identifier.
        keep_mask: One-dimensional boolean CPU tensor.
        kept_indices: Retained indices in ascending order.
        pruned_indices: Removed indices in ascending order.
        saliency: Normalized scores used for selection.
        mean_kept_redundancy: Mean over distinct retained pairs, or zero
            when fewer than two units are kept.
        qubo_energy: Full pruning objective including the cardinality constant.
        raw_cardinality_violation: Sum of absolute block count errors before repair.
        solver_time_s: Total wall time spent calling the sampler, in seconds.
    """

    layer_name: str
    keep_mask: torch.Tensor
    kept_indices: list[int]
    pruned_indices: list[int]
    saliency: np.ndarray
    mean_kept_redundancy: float
    qubo_energy: float
    raw_cardinality_violation: int
    solver_time_s: float


def _output_width(layer):
    """Return the number of prunable outputs."""
    if isinstance(layer, nn.Linear):
        return layer.out_features
    if isinstance(layer, nn.Conv2d):
        return layer.out_channels
    raise ValueError("layer must be nn.Linear or nn.Conv2d")


def _require_unparametrized(layer):
    """Reject parametrizations and weight/spectral norm hooks before masking or slicing."""
    if parametrize.is_parametrized(layer):
        raise ValueError("QPrune cannot mask or slice parametrized layers")
    direct = dict(layer.named_parameters(recurse=False))
    for name in ("weight", "bias"):
        value = getattr(layer, name, None)
        if value is not None and not (
                isinstance(value, nn.Parameter) and direct.get(name) is value):
            raise ValueError("QPrune cannot mask or slice parametrized layers")


def _require_real(tensor):
    """Reject values that would lose their imaginary component on conversion."""
    if tensor.is_complex():
        raise ValueError("complex-valued tensors are not supported")


def _similarity(gram):
    """Normalize a Gram matrix to absolute pairwise similarities."""
    norms = np.sqrt(gram.diagonal().clip(min=0))
    scale = np.outer(norms, norms)
    result = np.divide(np.abs(gram), scale, out=np.zeros_like(gram), where=scale > 0)
    np.fill_diagonal(result, 0)
    return result.clip(max=1)


class _ActivationStatistics:
    """Accumulate channel scores and pooled, centered covariance across batches."""

    def __init__(self, layer, config):
        width = _output_width(layer)
        self.axis = -1 if isinstance(layer, nn.Linear) else -3
        self.metric = config.saliency_metric
        self.scores = np.zeros(width)
        self.count = 0
        self.origin = None
        self.mean = np.zeros(width)
        self.gram = (np.zeros((width, width)) if config.redundancy_metric == "activation_corr"
                     else None)

    def _rows(self, tensor):
        """Flatten all observation axes and retain the unit axis."""
        _require_real(tensor)
        return tensor.detach().movedim(self.axis, -1).reshape(-1, self.mean.size).double().cpu()

    def observe(self, tensor):
        """Merge one activation batch using the parallel covariance identity."""
        rows = self._rows(tensor).numpy()
        size = len(rows)
        if not size:
            return
        if self.metric == "activation_norm":
            self.scores += np.einsum("ij,ij->j", rows, rows)
        if self.gram is not None:
            # Keep both batch and pooled means relative to the same observed row.
            if self.origin is None:
                self.origin = rows[0].copy()
            shifted = rows - self.origin
            batch_mean = shifted.mean(axis=0)
            centered = shifted - batch_mean
            delta = batch_mean - self.mean
            self.gram += centered.T @ centered
            self.gram += np.outer(delta, delta) * (size * self.count / (size + self.count))
            self.mean += delta * (size / (size + self.count))
        self.count += size

    def collect(self, model, layer, batches, loss_fn):
        """Collect in eval mode, restoring hooks and mixed training modes on exit."""
        taylor = self.metric == "taylor_first_order"
        if taylor and loss_fn is None:
            raise ValueError("taylor_first_order requires loss_fn")

        def capture(_module, _args, output):
            self.observe(output)
            if not taylor:
                return None
            # Keep the pre-nonlinearity value even with a downstream inplace ReLU.
            output.requires_grad_(True)
            targets.append(output)
            return output.clone()

        modes = [(module, module.training) for module in model.modules()]
        handle = layer.register_forward_hook(capture)
        try:
            model.eval()
            with torch.set_grad_enabled(taylor):
                for batch in batches:
                    targets = []
                    prediction = model(batch)
                    if not taylor:
                        continue
                    if not targets:
                        raise ValueError("calibration forward did not execute layer")
                    loss = loss_fn(prediction)
                    if not loss.requires_grad:
                        raise ValueError("taylor_first_order loss must require gradients")
                    grads = torch.autograd.grad(loss, targets, allow_unused=True)
                    for target, grad in zip(targets, grads):
                        if grad is not None:
                            products = self._rows(target) * self._rows(grad)
                            self.scores += products.abs().sum(0).numpy()
        finally:
            handle.remove()
            for module, training in modes:
                module.training = training
        if not self.count:
            raise ValueError("activation statistics require calibration observations at the layer")


def _validate_problem(saliency, redundancy, num_keep):
    """Check the objective's domain before submitting a solver job."""
    scores = np.asarray(saliency, dtype=np.float64)
    pairs = np.asarray(redundancy, dtype=np.float64)
    if scores.ndim != 1 or not _integer(num_keep, 1) or num_keep >= scores.size:
        raise ValueError("num_keep must satisfy 1 <= num_keep < len(saliency) for a score vector")
    if pairs.shape != (scores.size, scores.size):
        raise ValueError("redundancy must be square with one row per unit")
    if not (np.all((0 <= scores) & (scores <= 1)) and np.all((0 <= pairs) & (pairs <= 1))):
        raise ValueError("saliency and redundancy must contain finite values in [0, 1]")
    if not np.allclose(pairs, pairs.T) or pairs.diagonal().any():
        raise ValueError("redundancy must be symmetric with zero diagonal")
    pairs = 0.5 * (pairs + pairs.T)
    np.fill_diagonal(pairs, 0.0)
    return scores, pairs, int(num_keep)


def _repair(bits, qubo, budget):
    """Flip one eligible bit of minimum energy cost until the budget is met."""
    step = 1 if bits.sum() < budget else -1
    # For symmetric Q, adding i costs Q_ii + 2 sum_{j != i} Q_ij x_j.
    interactions = 2 * qubo
    np.fill_diagonal(interactions, 0)
    marginal = qubo.diagonal() + interactions @ bits
    for _ in range(abs(int(bits.sum()) - budget)):
        eligible = np.flatnonzero(bits == (step < 0))
        index = eligible[np.argmin(step * marginal[eligible])]
        bits[index] += step
        marginal += step * interactions[:, index]


class IsingStructuredPruner:
    """Select Linear outputs or Conv2d filters using a Kaiwu Ising optimizer.

    Args:
        sampler: Optimizer with solve(ising_mat) returning one or more spin rows.
            Required for Ising selection.
        config: Objective, calibration metrics and retention budget.

    Example:
        For a Linear, BatchNorm1d, Linear sequence in a classifier::

            pruner = IsingStructuredPruner(sampler, QPruneConfig(num_keep=16))
            result = pruner.prune_layer(model, model.fc1, calibration_batches)
            model.fc1, model.norm, model.fc2 = pruner.prune_sequential_pair(
                model.fc1, model.fc2, result.keep_mask, norm_layer=model.norm)
    """

    def __init__(self, sampler: Any = None, config: QPruneConfig | None = None):
        self.config = config or QPruneConfig()
        self.sampler = sampler
        if self.config.use_ising and not callable(getattr(sampler, "solve", None)):
            raise ValueError("Ising selection requires a sampler with solve(ising_mat)")

    def build_qubo_matrix(
        self, saliency: np.ndarray, redundancy: np.ndarray, num_keep: int
    ) -> np.ndarray:
        """Return symmetric Q with E(x) = x.T @ Q @ x + penalty * num_keep**2.

        Args:
            saliency: Normalized score per unit.
            redundancy: Symmetric zero-diagonal similarity matrix.
            num_keep: Desired number of retained units.
        """
        scores, pairs, num_keep = _validate_problem(saliency, redundancy, num_keep)
        penalty = self.config.cardinality_penalty
        qubo = self.config.redundancy_weight * pairs / 2 + penalty
        np.fill_diagonal(qubo, penalty * (1 - 2 * num_keep) - scores)
        return qubo

    def compute_layer_statistics(
        self, model: nn.Module, layer: nn.Module,
        calibration_inputs: Iterable[torch.Tensor] | torch.Tensor = (),
        loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Measure normalized saliency and absolute similarity for each output.

        Args:
            model: Model invoked on each calibration batch in evaluation mode.
            layer: Target Linear or Conv2d in the model.
            calibration_inputs: Input tensor or iterable of model input tensors.
                May be omitted for a weight-only objective.
            loss_fn: Scalar loss of the model prediction for Taylor scoring.

        Returns:
            NumPy score vector and symmetric zero-diagonal redundancy matrix.
        """
        width = _output_width(layer)
        weight = layer.weight
        _require_real(weight)
        metric = self.config.saliency_metric
        weights = None
        if metric in ("l1_weight", "l2_weight") or self.config.redundancy_metric == "weight_cosine":
            weights = weight.detach().reshape(width, -1).double().cpu().numpy()
        stats = None
        if metric in ("activation_norm", "taylor_first_order") or (
                self.config.redundancy_metric == "activation_corr"):
            stats = _ActivationStatistics(layer, self.config)
            batches = ((calibration_inputs,) if isinstance(calibration_inputs, torch.Tensor)
                       else calibration_inputs)
            stats.collect(model, layer, batches, loss_fn)
        if metric in ("l1_weight", "l2_weight"):
            scores = np.linalg.norm(weights, axis=1, ord=1 if metric == "l1_weight" else 2)
        else:
            scores = np.sqrt(stats.scores) if metric == "activation_norm" else stats.scores
        if self.config.redundancy_metric == "activation_corr":
            gram = stats.gram
        else:
            gram = weights @ weights.T
            if isinstance(layer, nn.Conv2d) and layer.groups > 1:
                # Weights from different groups act on disjoint input coordinates.
                groups = np.arange(width) // (width // layer.groups)
                gram[groups[:, None] != groups] = 0
        return scores / (scores.max() or 1), _similarity(gram)

    def _solve_block(self, scores, pairs, budget):
        """Decode the lowest-energy raw spin row and optionally repair its count."""
        qubo = self.build_qubo_matrix(scores, pairs, budget)
        ising, _ = qubo_matrix_to_ising_matrix(qubo)
        with kpp_caller_context("qprune"):
            start = time.perf_counter()
            samples = self.sampler.solve(ising)
            elapsed = time.perf_counter() - start
        spins = np.atleast_2d(np.asarray(samples))
        if (spins.ndim != 2 or spins.shape[0] == 0 or spins.shape[1] != len(scores) + 1
                or not np.isin(spins, (-1, 1)).all()):
            raise ValueError(f"sampler must return spin rows of length {len(scores) + 1}")
        candidates = (spins[:, :-1] == spins[:, -1:]).astype(int)
        energies = ((candidates @ qubo) * candidates).sum(axis=1)
        bits = candidates[energies.argmin()]
        violation = abs(int(bits.sum()) - budget)
        if violation and self.config.enforce_exact_cardinality:
            _repair(bits, qubo, budget)
        return bits, violation, elapsed

    def select_units(
        self, saliency: np.ndarray, redundancy: np.ndarray, num_keep: int, layer_name: str = ""
    ) -> QPruneResult:
        """Select a mask and evaluate its full-layer objective.

        Args:
            saliency: Normalized unit scores.
            redundancy: Absolute pairwise similarities with zero diagonal.
            num_keep: Retention budget. Block sizes and budgets each differ
                by at most one across blocks. Greedy ties prefer earlier units.
            layer_name: Identifier recorded in the result.
        """
        scores, pairs, num_keep = _validate_problem(saliency, redundancy, num_keep)
        order = np.argsort(-scores, kind="stable")
        mask = np.zeros(len(scores), dtype=bool)
        violation, elapsed = 0, 0.0
        if self.config.use_ising:
            blocks = math.ceil(len(scores) / self.config.max_qubo_vars)
            base, extra = divmod(num_keep, blocks)
            for index in range(blocks):
                block = order[index::blocks] if blocks > 1 else np.arange(len(scores))
                budget = base + int(index < extra)
                if budget in (0, len(block)):
                    mask[block] = bool(budget)
                    continue
                bits, error, seconds = self._solve_block(
                    scores[block], pairs[np.ix_(block, block)], budget)
                mask[block] = bits
                violation += error
                elapsed += seconds
        else:
            mask[order[:num_keep]] = True
        if violation:
            logger.info("Layer %r raw cardinality violation: %d", layer_name, violation)
        kept = np.flatnonzero(mask)
        pair_sum = float(pairs[np.ix_(kept, kept)].sum() / 2)
        count = len(kept)
        energy = (-scores[mask].sum() + self.config.redundancy_weight * pair_sum
                  + self.config.cardinality_penalty * (count - num_keep) ** 2)
        return QPruneResult(
            layer_name=layer_name, keep_mask=torch.from_numpy(mask), kept_indices=kept.tolist(),
            pruned_indices=np.flatnonzero(~mask).tolist(), saliency=scores.copy(),
            mean_kept_redundancy=pair_sum / math.comb(count, 2) if count >= 2 else 0.0,
            qubo_energy=float(energy), raw_cardinality_violation=violation, solver_time_s=elapsed)

    @staticmethod
    @torch.no_grad()
    def apply_mask_in_place(layer: nn.Module, keep_mask: torch.Tensor) -> None:
        """Zero unselected weight rows and biases once, preserving parameter objects.

        Args:
            layer: Linear or Conv2d whose weights will be modified.
            keep_mask: Boolean vector with one entry per output.
        """
        keep = _checked_mask(layer, keep_mask)
        layer.weight[~keep] = 0
        if layer.bias is not None:
            layer.bias[~keep] = 0

    @staticmethod
    @torch.no_grad()
    def prune_sequential_pair(
        layer: nn.Linear | nn.Conv2d, next_layer: nn.Linear | nn.Conv2d | None,
        keep_mask: torch.Tensor, norm_layer: nn.BatchNorm1d | nn.BatchNorm2d | None = None,
    ) -> tuple[nn.Module, ...]:
        """Return independent compressed modules in forward order.

        Args:
            layer: Producer whose output dimension shrinks.
            next_layer: Optional same-family consumer whose input dimension shrinks.
                Grouped convolutions need equal retained counts in each group.
            keep_mask: Boolean vector selecting a nonempty proper subset.
            norm_layer: Optional intervening BatchNorm matching the producer.
                The reference forward masks removed channels after normalization.

        Returns:
            Compressed producer, followed by any supplied normalization and consumer.
        """
        keep = _checked_mask(layer, keep_mask)
        if not keep.any() or keep.all():
            raise ValueError("physical slicing needs a nonempty proper subset of outputs")
        linear = isinstance(layer, nn.Linear)
        result = [_slice_affine(layer, keep, output=True)]
        if norm_layer is not None:
            if (not isinstance(norm_layer, nn.BatchNorm1d if linear else nn.BatchNorm2d)
                    or norm_layer.num_features != keep.numel()):
                raise ValueError("BatchNorm type and width must match the producer")
            _require_unparametrized(norm_layer)
            norm = deepcopy(norm_layer)
            norm.num_features = int(keep.sum())
            for name in ("weight", "bias", "running_mean", "running_var"):
                value = getattr(norm_layer, name)
                if value is not None:
                    sliced = value[keep.to(value.device)]
                    if isinstance(value, nn.Parameter):
                        sliced = nn.Parameter(sliced, requires_grad=value.requires_grad)
                    setattr(norm, name, sliced)
            result.append(norm)
        if next_layer is not None:
            if not isinstance(next_layer, nn.Linear if linear else nn.Conv2d):
                raise ValueError("producer and consumer must both be Linear or both be Conv2d")
            width = next_layer.in_features if linear else next_layer.in_channels
            if width != keep.numel():
                raise ValueError("consumer input width must match the producer output width")
            _require_unparametrized(next_layer)
            inputs = keep.to(next_layer.weight.device)
            result.append(_slice_affine(next_layer, inputs, output=False))
        return tuple(result)

    def prune_layer(
        self, model: nn.Module, layer: nn.Module,
        calibration_inputs: Iterable[torch.Tensor] | torch.Tensor = (),
        loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        layer_name: str = "",
    ) -> QPruneResult:
        """Measure the layer, select units using the configured budget, and mask it once.

        Args:
            model: Model containing the target layer.
            layer: Linear or Conv2d to modify.
            calibration_inputs: Batches passed to compute_layer_statistics.
            loss_fn: Scalar calibration loss for Taylor scoring.
            layer_name: Layer identifier for diagnostics.

        Returns:
            Selected mask, scores and solver diagnostics.
        """
        width = _output_width(layer)
        _require_unparametrized(layer)
        budget = self.config.num_keep
        if budget is None:
            budget = min(width - 1, max(1, round(width * self.config.keep_ratio)))
        if not 1 <= budget < width:
            raise ValueError("num_keep must be at least one and less than the output width")
        scores, pairs = self.compute_layer_statistics(model, layer, calibration_inputs, loss_fn)
        result = self.select_units(scores, pairs, budget, layer_name)
        self.apply_mask_in_place(layer, result.keep_mask)
        return result


def _checked_mask(layer, keep_mask):
    """Check mask dtype and width before indexing parameters."""
    width = _output_width(layer)
    if (not isinstance(keep_mask, torch.Tensor) or keep_mask.dtype != torch.bool
            or keep_mask.shape != (width,)):
        raise ValueError(f"keep_mask must be a boolean vector of length {width}")
    _require_unparametrized(layer)
    return keep_mask.to(layer.weight.device)


def _slice_affine(layer, keep, output):
    """Slice one side of a Linear or Conv2d, preserving convolution geometry."""
    count = int(keep.sum())
    weight = layer.weight
    if isinstance(layer, nn.Linear):
        smaller = nn.Linear(layer.in_features if output else count,
                            count if output else layer.out_features,
                            bias=layer.bias is not None, device="meta")
        sliced = weight[keep] if output else weight[:, keep]
    else:
        masks = keep.reshape(layer.groups, -1)
        if not torch.all(masks.sum(1) == masks[0].sum()):
            raise ValueError("grouped Conv2d requires equal retained counts per group")
        smaller = nn.Conv2d(layer.in_channels if output else count,
                            count if output else layer.out_channels, layer.kernel_size,
                            layer.stride, layer.padding, layer.dilation, layer.groups,
                            layer.bias is not None, layer.padding_mode, device="meta")
        if output:
            sliced = weight[keep]
        else:
            groups = weight.chunk(layer.groups, dim=0)
            sliced = torch.cat([group[:, mask] for group, mask in zip(groups, masks)])
    smaller.weight = nn.Parameter(sliced, requires_grad=weight.requires_grad)
    if layer.bias is not None:
        bias = layer.bias[keep] if output else layer.bias.clone()
        smaller.bias = nn.Parameter(bias, requires_grad=layer.bias.requires_grad)
    return smaller.train(layer.training)
