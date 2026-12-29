"""Hard-mask feature selection wrapper for PyTorch models."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from math import ceil

import numpy as np
import torch
from torch import nn

from .qubo import solve_qubo

Batch = tuple[torch.Tensor, torch.Tensor]
LossFunction = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
_CARDINALITY_PENALTY = 10.0


def _tensor_to_numpy(
    tensor: torch.Tensor,
    dtype: type | np.dtype | None = None,
) -> np.ndarray:
    """Convert a tensor to a NumPy array without using the PyTorch NumPy bridge.

    Args:
        tensor: Tensor to convert.
        dtype: Optional NumPy-compatible dtype for the returned array.

    Returns:
        The tensor values as a NumPy array.
    """
    array = np.array(tensor.detach().cpu().tolist())
    if dtype is not None:
        return array.astype(dtype)
    return array


class FeatureSelectionWrapper(nn.Module):
    """Wrap a PyTorch model with a hard 0/1 feature-selection mask.

    Args:
        model: PyTorch model that receives masked inputs.
        feature_dim: Number of input features controlled by the mask.
        lambda_reg: Linear penalty applied to selected features.
        cardinality_k: Optional target number of selected features.
        min_selected_features: Optional lower bound for selected features.
        max_selected_features: Optional upper bound for selected features.
        solver: Built-in solver name, such as ``"local_search"``, ``"sa"``,
            ``"split_sa"``, or ``"kaiwu_cim"``.
        mask_update_epochs: Optional number of epochs between mask updates.
        input_feature_axis: Axis that contains the selectable features.
        solver_kwargs: Optional keyword arguments passed to the solver.
        cardinality_penalty: Quadratic penalty weight for ``cardinality_k``.
        learnable_replacement: If ``True``, replace excluded features with a
            learned vector instead of zeros.
        ema_decay: Optional exponential moving average decay in ``[0, 1)`` for
            mask gradients and Hessians across updates.
        max_support_changes: Optional cap on the number of mask bit flips
            accepted per QUBO update.

    Returns:
        FeatureSelectionWrapper: Initialized PyTorch feature-selection wrapper.

    Raises:
        TypeError: If ``model`` is not an ``nn.Module``.
        ValueError: If feature counts, feature-count bounds, or solver names are
            invalid.

    Examples:
        >>> import torch
        >>> from torch import nn
        >>> from torch.utils.data import DataLoader, TensorDataset
        >>> from kaiwu.torch_plugin.aifs import FeatureSelectionWrapper
        >>> input_feature = torch.randn(16, 3)
        >>> target = 2.0 * input_feature[:, :1] - 3.0 * input_feature[:, 1:2]
        >>> loader = DataLoader(TensorDataset(input_feature, target), batch_size=16)
        >>> model = nn.Linear(3, 1)
        >>> selector = FeatureSelectionWrapper(
        ...     model,
        ...     feature_dim=3,
        ...     cardinality_k=2,
        ...     solver="local_search",
        ...     solver_kwargs={"max_iter": 200},
        ...     mask_update_epochs=5,
        ... )
        >>> optimizer = torch.optim.SGD(selector.model.parameters(), lr=0.1)
        >>> loss = selector.fit_weights(loader, nn.MSELoss(), optimizer, train_epochs=1)
        >>> isinstance(loss, float)
        True
    """

    def __init__(
        self,
        model: nn.Module,
        feature_dim: int,
        lambda_reg: float = 0.0,
        cardinality_k: int | None = None,
        min_selected_features: int | None = None,
        max_selected_features: int | None = None,
        solver: str = "local_search",
        mask_update_epochs: int | None = None,
        input_feature_axis: int = -1,
        solver_kwargs: dict[str, object] | None = None,
        cardinality_penalty: float = _CARDINALITY_PENALTY,
        learnable_replacement: bool = False,
        ema_decay: float | None = None,
        max_support_changes: int | None = None,
    ) -> None:

        super().__init__()
        explicit_min = min_selected_features is not None
        feature_dim = int(feature_dim)
        max_selected_features = (
            feature_dim
            if max_selected_features is None
            else int(max_selected_features)
        )
        min_selected_features = (
            min(max(1, ceil(0.2 * feature_dim)), max_selected_features)
            if min_selected_features is None
            else int(min_selected_features)
        )
        (
            resolved_cardinality_penalty,
            resolved_ema_decay,
            resolved_max_changes,
        ) = self._validate_update_options(
            cardinality_penalty,
            ema_decay,
            max_support_changes,
        )

        self.model = model
        self.feature_dim = feature_dim
        self.lambda_reg = float(lambda_reg)
        self.cardinality_k = cardinality_k
        self.cardinality_penalty = resolved_cardinality_penalty
        self.min_selected_features = min_selected_features
        self.max_selected_features = max_selected_features
        self.solver = str(solver)
        self.solver_kwargs = {} if solver_kwargs is None else dict(solver_kwargs)
        self.mask_update_epochs = (
            None if mask_update_epochs is None else int(mask_update_epochs)
        )
        self.input_feature_axis = int(input_feature_axis)
        self.ema_decay = resolved_ema_decay
        self.max_support_changes = resolved_max_changes
        self._min_selected_features_explicit = explicit_min
        self._trained_epochs = 0
        self._gradient_ema: np.ndarray | None = None
        self._hessian_ema: np.ndarray | None = None
        self.register_buffer("mask", torch.ones(self.feature_dim))
        self.replacement: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.feature_dim))
            if learnable_replacement
            else None
        )

    @staticmethod
    def _validate_update_options(
        cardinality_penalty: float,
        ema_decay: float | None,
        max_support_changes: int | None,
    ) -> tuple[float, float | None, int | None]:
        """Validate optional AIFS update-stability parameters."""
        resolved_penalty = float(cardinality_penalty)
        if resolved_penalty < 0.0:
            raise ValueError("cardinality_penalty must be non-negative")
        resolved_ema = None if ema_decay is None else float(ema_decay)
        if resolved_ema is not None and not 0.0 <= resolved_ema < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        resolved_cap = (
            None if max_support_changes is None else int(max_support_changes)
        )
        if resolved_cap is not None and resolved_cap < 0:
            raise ValueError("max_support_changes must be non-negative")
        return resolved_penalty, resolved_ema, resolved_cap

    def _mask_view(
        self,
        input_feature: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Reshape a one-dimensional mask for broadcasting over an input tensor.

        Args:
            input_feature: Input tensor that will be multiplied by the mask.
            mask: One-dimensional feature mask.

        Returns:
            The mask reshaped and typed for broadcasting with ``input_feature``.

        Raises:
            ValueError: If ``input_feature`` has no dimensions or the configured
                feature axis does not match ``feature_dim``.
        """
        if input_feature.ndim == 0:
            raise ValueError("input_feature must have at least one dimension")
        axis = self.input_feature_axis % input_feature.ndim
        axis_size = input_feature.shape[axis]
        if axis_size != self.feature_dim:
            raise ValueError(
                f"input feature axis has size {axis_size}, "
                f"expected {self.feature_dim}"
            )
        shape = [1] * input_feature.ndim
        shape[axis] = self.feature_dim
        return mask.reshape(tuple(shape)).to(
            device=input_feature.device,
            dtype=input_feature.dtype,
        )

    def apply_mask(
        self,
        input_feature: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the current or provided feature mask to an input tensor.

        Args:
            input_feature: Input tensor to mask.
            mask: Optional mask to use instead of ``self.mask``.

        Returns:
            The masked input tensor.
        """
        resolved_mask = self.mask if mask is None else mask
        mask_view = self._mask_view(input_feature, resolved_mask)
        if self.replacement is None:
            return input_feature * mask_view
        replacement_view = self._mask_view(input_feature, self.replacement)
        return input_feature * mask_view + (1.0 - mask_view) * replacement_view

    def forward(self, input_feature: torch.Tensor) -> torch.Tensor:
        """Run a forward pass with the feature-selection mask applied.

        Args:
            input_feature: Input tensor for the wrapped model.

        Returns:
            The wrapped model output for the masked input.
        """
        return self.model(self.apply_mask(input_feature))

    def fit_weights(
        self,
        data_loader: Iterable[Batch],
        loss_fn: LossFunction,
        optimizer: torch.optim.Optimizer,
        train_epochs: int = 1,
        hessian_mode: str = "full",
    ) -> float:
        """Train wrapped-model weights and optionally refresh the feature mask.

        Args:
            data_loader: Iterable that yields ``(input_batch, target_batch)``.
            loss_fn: Loss function returning a scalar tensor.
            optimizer: Optimizer for the wrapped model parameters. For
                ``torch.optim.LBFGS``, use a deterministic full batch.
                Only the first evaluation updates running statistics
                in BatchNorm and InstanceNorm.
                Only an automatic change of mask resets the built-in LBFGS
                iteration count, restarting its history at the next step.
                Use a fresh optimizer after changing the mask or objective
                outside this method.
            train_epochs: Number of training epochs to run.
            hessian_mode: Curvature mode passed to ``update_mask``
                (``"full"``, ``"diagonal"``, or ``"first_order"``).

        Returns:
            Mean pre-step loss over all processed batches. Repeated LBFGS
            closure evaluations count only once per batch.

        Raises:
            ValueError: If ``data_loader`` yields no batches or ``loss_fn`` does
                not return a scalar tensor.
        """
        train_epochs = int(train_epochs)
        self.train()
        train_grad_enabled = torch.is_grad_enabled()
        total_loss = 0.0
        batch_count = 0

        for _ in range(train_epochs):
            epoch_batches = 0
            # Restore the caller's mode even if a batch fails while the
            # caller still holds a suspended generator.
            with torch.set_grad_enabled(train_grad_enabled):
                for input_batch, target_batch in data_loader:
                    # A generator can suspend inside no_grad while yielding frozen
                    # features. Restore its mode before requesting the next batch.
                    with torch.set_grad_enabled(train_grad_enabled):
                        input_batch = input_batch.to(self.mask.device)
                        target_batch = target_batch.to(self.mask.device)
                        loss = self._fit_batch(input_batch, target_batch, loss_fn, optimizer)
                    total_loss += float(loss.detach())
                    batch_count += 1
                    epoch_batches += 1
            if epoch_batches == 0:
                raise ValueError("data_loader produced no batches")
            self._trained_epochs += 1
            if (
                self.mask_update_epochs is not None
                and self.mask_update_epochs > 0
                and self._trained_epochs % self.mask_update_epochs == 0
            ):
                previous = (
                    self.mask.clone() if optimizer.__class__ is torch.optim.LBFGS else None
                )
                self.update_mask(data_loader, loss_fn, hessian_mode=hessian_mode)
                if previous is not None and not torch.equal(previous, self.mask):
                    # PyTorch LBFGS keeps global state on its first parameter.
                    # Its first iteration rebuilds the direction and curvature
                    # pairs without mixing gradients from different masks.
                    first = optimizer.param_groups[0]["params"][0]
                    optimizer.state[first]["n_iter"] = 0

        if batch_count == 0:
            raise ValueError("data_loader produced no batches")
        return total_loss / batch_count

    def _fit_batch(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        loss_fn: LossFunction,
        optimizer: torch.optim.Optimizer,
    ) -> torch.Tensor:
        """Run one optimizer step and return its initial loss."""
        def closure() -> torch.Tensor:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(self(inputs), targets)
            if loss.ndim != 0:
                raise ValueError("loss_fn must return a scalar tensor")
            loss.backward()
            return loss

        if isinstance(optimizer, torch.optim.LBFGS):
            return self._lbfgs_step(optimizer, closure, inputs.device.type)
        loss = closure()
        optimizer.step()
        return loss

    def _lbfgs_step(
        self, optimizer: torch.optim.LBFGS, closure: Callable[[], torch.Tensor], device: str,
    ) -> torch.Tensor:
        """Evaluate trial weights without counting extra batches in normalization."""
        tracked = None
        instances = (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)

        def evaluate():
            nonlocal tracked
            if tracked is None:
                loss = closure()
                # Discover modules after the first pass to include lazy BatchNorm.
                kinds = (
                    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm,
                    *instances,
                )
                tracked = [
                    (m, m.running_mean, m.running_var, isinstance(m, instances))
                    for m in self.modules()
                    if isinstance(m, kinds) and m.training and m.track_running_stats
                ]
                return loss

            # Keep training-mode normalization even for rejected line-search trials.
            try:
                # InstanceNorm still updates supplied buffers when the flag is off.
                for module, mean, var, per_instance in tracked:
                    if per_instance and mean is not None and var is not None:
                        module.running_mean = mean.clone()
                        module.running_var = var.clone()
                    else:
                        module.track_running_stats = False
                return closure()
            finally:
                for module, mean, var, per_instance in tracked:
                    if per_instance and mean is not None and var is not None:
                        module.running_mean, module.running_var = mean, var
                    else:
                        module.track_running_stats = True

        if torch.is_autocast_enabled(device) and torch.is_autocast_cache_enabled():
            # Trial weights change within a single step. Discard any pre-step
            # casts and keep autocast active without reusing trial weights.
            torch.clear_autocast_cache()
            with torch.autocast(device, cache_enabled=False):
                return optimizer.step(evaluate)
        return optimizer.step(evaluate)

    def compute_mask_derivatives(
        self,
        data_loader: Iterable[Batch],
        loss_fn: LossFunction,
        hessian_mode: str = "full",
        max_samples: int | None = 1000,
        hessian_chunk_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the loss gradient and Hessian with respect to a soft mask.

        Args:
            data_loader: Iterable that yields ``(input_batch, target_batch)``.
            loss_fn: Loss function returning a scalar tensor.
            hessian_mode: ``"full"`` for the full Hessian, ``"diagonal"`` for
                diagonal-only entries, or ``"first_order"`` for zero curvature.
            max_samples: Optional maximum number of samples used for derivatives.
            hessian_chunk_size: Row batch size for vectorized Hessian VJPs.

        Returns:
            A tuple containing the mask gradient and Hessian as NumPy arrays.

        Raises:
            ValueError: If ``hessian_mode`` or ``hessian_chunk_size`` is
                invalid, ``data_loader`` yields no batches, or ``loss_fn`` does
                not return a scalar tensor.
        """
        if hessian_mode not in {"full", "diagonal", "first_order"}:
            raise ValueError(
                "hessian_mode must be 'full', 'diagonal', or 'first_order'"
            )
        if int(hessian_chunk_size) < 1:
            raise ValueError("hessian_chunk_size must be a positive integer")

        input_batches: list[torch.Tensor] = []
        target_batches: list[torch.Tensor] = []
        count = 0
        for input_batch, target_batch in data_loader:
            input_batches.append(input_batch)
            target_batches.append(target_batch)
            count += len(input_batch)
            if max_samples is not None and count >= max_samples:
                break

        if not input_batches:
            raise ValueError("data_loader produced no batches")
        input_all = torch.cat(input_batches, dim=0)
        target_all = torch.cat(target_batches, dim=0)
        if max_samples is not None:
            input_all = input_all[:max_samples]
            target_all = target_all[:max_samples]
        input_all = input_all.to(self.mask.device)
        target_all = target_all.to(self.mask.device)
        was_training = self.training
        parameters = list(self.parameters())
        original_requires_grad = [p.requires_grad for p in parameters]
        self.eval()
        for parameter in parameters:
            parameter.requires_grad_(False)

        try:
            continuous_mask = (
                self.mask.detach().clone().to(dtype=input_all.dtype).requires_grad_(True)
            )
            loss = loss_fn(
                self.model(self.apply_mask(input_all, continuous_mask)),
                target_all,
            )
            if loss.ndim != 0:
                raise ValueError("loss_fn must return a scalar tensor")
            gradient = torch.autograd.grad(
                loss,
                continuous_mask,
                create_graph=hessian_mode != "first_order",
            )[0]
            hessian = self._compute_hessian(
                gradient,
                continuous_mask,
                hessian_mode,
                int(hessian_chunk_size),
            )
        finally:
            for parameter, requires_grad in zip(
                parameters,
                original_requires_grad,
            ):
                parameter.requires_grad_(requires_grad)
            self.train(was_training)

        hessian = 0.5 * (hessian + hessian.T)
        return (
            _tensor_to_numpy(gradient, dtype=float),
            _tensor_to_numpy(hessian, dtype=float),
        )

    @staticmethod
    def _compute_hessian(
        gradient: torch.Tensor,
        continuous_mask: torch.Tensor,
        hessian_mode: str,
        chunk_size: int,
    ) -> torch.Tensor:
        """Compute the mask Hessian in vectorized VJP chunks."""
        num_features = continuous_mask.numel()
        if hessian_mode == "first_order" or not gradient.requires_grad:
            return torch.zeros(
                (num_features, num_features),
                device=gradient.device,
                dtype=gradient.dtype,
            )
        rows: list[torch.Tensor] = []
        for start in range(0, num_features, chunk_size):
            stop = min(start + chunk_size, num_features)
            size = stop - start
            grad_outputs = torch.zeros(
                (size, num_features),
                device=gradient.device,
                dtype=gradient.dtype,
            )
            local = torch.arange(size, device=gradient.device)
            grad_outputs[local, start + local] = 1.0
            chunk = torch.autograd.grad(
                gradient,
                continuous_mask,
                grad_outputs=grad_outputs,
                retain_graph=stop < num_features,
                allow_unused=True,
                is_grads_batched=True,
            )[0]
            if chunk is None:
                chunk = torch.zeros(
                    (size, num_features),
                    device=gradient.device,
                    dtype=gradient.dtype,
                )
            rows.append(chunk)
        hessian = torch.cat(rows, dim=0)
        if hessian_mode == "diagonal":
            return torch.diag(torch.diagonal(hessian))
        return hessian

    def _apply_derivative_ema(
        self,
        gradient: np.ndarray,
        hessian: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update and return EMA-smoothed mask gradient and Hessian."""
        if self._gradient_ema is None or self._hessian_ema is None:
            self._gradient_ema = gradient.copy()
            self._hessian_ema = hessian.copy()
        else:
            decay = float(self.ema_decay)
            self._gradient_ema = decay * self._gradient_ema + (1.0 - decay) * gradient
            self._hessian_ema = decay * self._hessian_ema + (1.0 - decay) * hessian
        return self._gradient_ema.copy(), self._hessian_ema.copy()

    @staticmethod
    def _limit_support_changes(
        current_mask: np.ndarray,
        proposed_mask: np.ndarray,
        quadratic_matrix: np.ndarray,
        linear_vector: np.ndarray,
        max_changes: int,
    ) -> np.ndarray:
        """Limit the number of proposed mask changes.

        Args:
            current_mask: Binary feature mask before the update.
            proposed_mask: Binary feature mask returned by the solver.
            quadratic_matrix: Quadratic term of the mask objective.
            linear_vector: Linear term of the mask objective.
            max_changes: Maximum number of bits that can change.

        Returns:
            The proposal if it is within the limit, otherwise the current
            mask with up to ``max_changes`` improving flips toward the proposal.
        """
        accepted = np.asarray(current_mask, dtype=int).copy()
        proposed = np.asarray(proposed_mask, dtype=int)
        remaining = np.flatnonzero(accepted != proposed)
        if remaining.size <= max_changes:
            return proposed.copy()

        quadratic = 0.5 * (quadratic_matrix + quadratic_matrix.T)
        diagonal = np.diag(quadratic)
        for _ in range(max_changes):
            direction = (proposed[remaining] - accepted[remaining]).astype(float)
            deltas = direction * (
                linear_vector[remaining] + (quadratic @ accepted)[remaining]
            ) + 0.5 * (direction**2) * diagonal[remaining]
            best_pos = int(np.argmin(deltas))
            if float(deltas[best_pos]) >= 0.0:
                break
            best_index = int(remaining[best_pos])
            accepted[best_index] = proposed[best_index]
            remaining = np.delete(remaining, best_pos)
        return accepted

    def _build_qubo(
        self,
        gradient: np.ndarray,
        hessian: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build QUBO quadratic and linear terms from mask derivatives.

        Args:
            gradient: Loss gradient with respect to the mask.
            hessian: Loss Hessian with respect to the mask.

        Returns:
            A tuple containing the quadratic matrix and linear vector.
        """
        current_mask = _tensor_to_numpy(self.mask, dtype=float)
        quadratic_matrix = np.asarray(hessian, dtype=float).copy()
        linear_vector = (
            np.asarray(gradient, dtype=float)
            - quadratic_matrix @ current_mask
            + self.lambda_reg
        )
        if self.cardinality_k is not None:
            quadratic_matrix += (
                2.0 * self.cardinality_penalty * np.ones_like(quadratic_matrix)
            )
            linear_vector -= 2.0 * self.cardinality_penalty * self.cardinality_k
        return quadratic_matrix, linear_vector

    def _project_selected_feature_count(
        self,
        candidate_mask: np.ndarray,
        quadratic_matrix: np.ndarray,
        linear_vector: np.ndarray,
    ) -> np.ndarray:
        """Project a candidate mask into the configured feature-count bounds.

        Args:
            candidate_mask: Binary mask proposed by the QUBO solver.
            quadratic_matrix: QUBO quadratic term.
            linear_vector: QUBO linear term.

        Returns:
            A binary mask whose selected-feature count satisfies the bounds.

        Raises:
            ValueError: If ``candidate_mask`` has the wrong shape or contains
                non-binary values.
        """
        projected = np.asarray(candidate_mask, dtype=int).copy()
        if projected.shape != (self.feature_dim,):
            raise ValueError(f"candidate_mask must have shape ({self.feature_dim},)")
        if not np.all((projected == 0) | (projected == 1)):
            raise ValueError("candidate_mask must contain only binary 0/1 values")

        def objective_after_change(index: int, value: int) -> float:
            """Evaluate the QUBO objective after flipping one projected bit.

            Args:
                index: Candidate mask index to change.
                value: Binary value to assign at ``index``.

            Returns:
                Objective value after the candidate change.
            """
            changed = projected.copy()
            changed[index] = value
            return float(
                0.5 * changed @ quadratic_matrix @ changed
                + linear_vector @ changed
            )

        selected_count = int(projected.sum())
        while selected_count > self.max_selected_features:
            selected_indices = np.flatnonzero(projected)
            drop_index = min(
                selected_indices,
                key=lambda index: (
                    objective_after_change(int(index), 0),
                    int(index),
                ),
            )
            projected[int(drop_index)] = 0
            selected_count -= 1

        enforce_minimum = self._min_selected_features_explicit or selected_count == 0
        while enforce_minimum and selected_count < self.min_selected_features:
            unselected_indices = np.flatnonzero(projected == 0)
            add_index = min(
                unselected_indices,
                key=lambda index: (
                    objective_after_change(int(index), 1),
                    int(index),
                ),
            )
            projected[int(add_index)] = 1
            selected_count += 1

        return projected

    def update_mask(
        self,
        data_loader: Iterable[Batch],
        loss_fn: LossFunction,
        hessian_mode: str = "full",
        max_samples: int | None = 1000,
    ) -> np.ndarray:
        """Compute and store one updated feature mask.

        Args:
            data_loader: Iterable that yields ``(input_batch, target_batch)``.
            loss_fn: Loss function returning a scalar tensor.
            hessian_mode: ``"full"`` for the full Hessian or ``"diagonal"`` for
                diagonal-only Hessian rows.
            max_samples: Optional maximum number of samples used for derivatives.

        Returns:
            The newly selected binary mask as a NumPy array.

        Raises:
            ValueError: If derivative computation or projection validation fails.
            RuntimeError: If the configured QUBO solver fails.
        """
        gradient, hessian = self.compute_mask_derivatives(
            data_loader,
            loss_fn,
            hessian_mode,
            max_samples,
        )
        if self.ema_decay is not None:
            gradient, hessian = self._apply_derivative_ema(gradient, hessian)
        quadratic_matrix, linear_vector = self._build_qubo(gradient, hessian)
        current_mask = _tensor_to_numpy(self.mask, dtype=int)
        selected = solve_qubo(
            quadratic_matrix,
            linear_vector,
            current_mask,
            self.solver,
            **self.solver_kwargs,
        )
        if self.max_support_changes is not None:
            selected = self._limit_support_changes(
                current_mask,
                selected,
                quadratic_matrix,
                linear_vector,
                self.max_support_changes,
            )
        selected = self._project_selected_feature_count(
            selected,
            quadratic_matrix,
            linear_vector,
        )
        value = torch.tensor(
            np.asarray(selected).tolist(),
            device=self.mask.device,
            dtype=self.mask.dtype,
        )
        with torch.no_grad():
            self.mask.copy_(value)
        return selected.copy()

    def get_support(self) -> np.ndarray:
        """Return the current feature mask as booleans.

        Returns:
            Boolean array where selected features are ``True``.
        """
        return _tensor_to_numpy(self.mask, dtype=bool)

    def selected_indices(self) -> np.ndarray:
        """Return the indices of currently selected features.

        Returns:
            One-dimensional array of selected feature indices.
        """
        return np.flatnonzero(self.get_support())

    def num_selected(self) -> int:
        """Return the number of currently selected features.

        Returns:
            Number of selected features in the current mask.
        """
        return int(self.mask.detach().sum())
