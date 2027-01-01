# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""
Quantum Variational Autoencoder (QVAE) model.

This module contains the QVAE class and supporting utilities for training
a QVAE with a Boltzmann machine prior.
"""

import abc
import logging
import math
import numbers

import torch
from torch import nn
import torch.nn.functional as F

from .qvae_dist_util import (
    FactorialBernoulliUtil,
    MixtureGeneric,
    validate_smoothing_beta,
)

logger = logging.getLogger(__name__)

_SUPPORTED_LOSS_TYPES = ("bernoulli", "mse")


def _is_real_numeric_tensor(tensor):
    """Return True if ``tensor`` has a real floating or integer dtype."""
    return not (tensor.dtype == torch.bool or tensor.is_complex()) and (
        tensor.is_floating_point()
        or tensor.dtype
        in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    )


def _validate_positive_int(value, name):
    """Validate that ``value`` is a strictly positive integer scalar."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(
            f"{name} must be a positive integer, got {type(value).__name__}."
        )
    int_value = int(value)
    if int_value <= 0:
        raise ValueError(f"{name} must be > 0, got {int_value}.")
    return int_value


def _validate_non_negative_real(value, name):
    """Validate that ``value`` is a finite non-negative real scalar."""
    if isinstance(value, bool):
        raise TypeError(
            f"{name} must be a finite non-negative real scalar, not bool."
        )
    if isinstance(value, torch.Tensor):
        if not _is_real_numeric_tensor(value):
            raise TypeError(
                f"{name} must be a real numeric scalar tensor, got dtype {value.dtype}."
            )
        if value.ndim != 0:
            raise ValueError(
                f"{name} must be a scalar tensor, got shape {tuple(value.shape)}."
            )
        float_value = float(value.item())
    elif isinstance(value, numbers.Real):
        float_value = float(value)
    else:
        raise TypeError(
            f"{name} must be a finite non-negative real scalar, got {type(value).__name__}."
        )
    if not math.isfinite(float_value) or float_value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")
    return float_value


def _validate_loss_type(loss_type):
    """Validate that ``loss_type`` is one of the supported QVAE loss types."""
    if not isinstance(loss_type, str) or loss_type not in _SUPPORTED_LOSS_TYPES:
        raise ValueError(f"Unsupported loss type: {loss_type}")
    return loss_type


# Base Class for all AutoEncoder models
class AutoEncoderBase(nn.Module):
    """
    Base class for AutoEncoders, providing common initialization and interfaces.

    Args:
        input_dimension (int or list of int): Dimensionality of input features.
            If list, only first element is used for now.
        activation_fct (callable, optional): Activation function for hidden layers.
        config (object): Configuration object with hyperparameters.
            Must contain `num_latent_units` (int > 0) and `loss_type` (str).
        ``**kwargs``: Additional keyword arguments for nn.Module.
    """

    def __init__(
        self, input_dimension=None, activation_fct=None, config=None, **kwargs
    ):
        super().__init__(**kwargs)

        # Validate and normalize input dimension without relying on assert
        if isinstance(input_dimension, list):
            if len(input_dimension) == 0:
                raise ValueError("Input dimension list must not be empty.")
            normalized_dims = [
                _validate_positive_int(dim, "input_dimension")
                for dim in input_dimension
            ]
        else:
            normalized_dims = [
                _validate_positive_int(input_dimension, "input_dimension")
            ]

        if config is None:
            raise ValueError("Config must not be None.")
        if not hasattr(config, "num_latent_units"):
            raise ValueError("Config must define num_latent_units.")
        latent_dimensions = _validate_positive_int(
            config.num_latent_units, "config.num_latent_units"
        )
        if not hasattr(config, "loss_type"):
            raise ValueError(
                "Config must contain loss_type (e.g., 'bernoulli' or 'mse')."
            )
        _validate_loss_type(config.loss_type)

        self._model_type = None
        self.config = config
        self._latent_dimensions = latent_dimensions
        self._input_dimension = normalized_dims[0]  # single input dimension
        self._activation_fct = activation_fct
        # Extra state persists the optional mean, including its unset state.
        self.register_buffer("_dataset_mean", None, persistent=False)

    @abc.abstractmethod
    def _create_encoder(self):
        """Create encoder network. Must be implemented in subclasses."""
        raise NotImplementedError

    @abc.abstractmethod
    def _create_decoder(self):
        """Create decoder network. Must be implemented in subclasses."""
        raise NotImplementedError

    @abc.abstractmethod
    def forward(self, x):
        """Forward pass. Must be implemented in subclasses."""
        raise NotImplementedError

    def _validate_feature_mean(self, mean, name="Dataset mean"):
        """Validate a scalar or 1-D per-feature mean tensor with finite values."""
        if isinstance(mean, bool):
            raise TypeError(
                f"{name} must be a real numeric scalar or 1-D tensor, not bool."
            )
        if isinstance(mean, torch.Tensor):
            tensor = mean.detach().clone()
        else:
            try:
                tensor = torch.as_tensor(mean).detach().clone()
            except (TypeError, ValueError, RuntimeError) as exc:
                raise TypeError(
                    f"{name} must be convertible to a real numeric tensor."
                ) from exc

        if not _is_real_numeric_tensor(tensor):
            raise TypeError(
                f"{name} must contain real numeric values, got dtype {tensor.dtype}."
            )
        if tensor.ndim > 1 or (
            tensor.ndim == 1 and tensor.shape[0] not in (1, self._input_dimension)
        ):
            raise ValueError(
                f"{name} must be a scalar or 1-D tensor of length 1 or "
                f"{self._input_dimension}, got shape {tuple(tensor.shape)}."
            )
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"{name} must contain only finite values.")
        return tensor

    def set_dataset_mean(self, mean):
        """
        Set nontrainable dataset statistics for encoder centering.

        Args:
            mean (torch.Tensor or scalar): Mean of the training data. ``None``
                disables centering. The mean is included in model checkpoints.
        """
        validated_mean = (
            None
            if mean is None
            else self._validate_feature_mean(mean, "Dataset mean")
        )
        self.register_buffer(
            "_dataset_mean",
            validated_mean,
            persistent=False,
        )

    def get_extra_state(self):
        """Return a tensor snapshot of the optional centering mean."""
        if self._dataset_mean is None:
            return torch.empty(0)
        return self._dataset_mean.detach().clone()

    def set_extra_state(self, state):
        """Restore the mean; an empty tensor represents disabled centering."""
        if not isinstance(state, torch.Tensor):
            raise TypeError("Dataset-mean checkpoint state must be a tensor")
        if state.numel() == 0:
            if state.ndim != 1:
                raise ValueError(
                    "Empty dataset-mean checkpoint state must be 1-D with shape (0,), "
                    f"got shape {tuple(state.shape)}."
                )
            self.set_dataset_mean(None)
            return
        self.set_dataset_mean(state)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        """Load centering state with legacy compatibility and parameter properties."""
        extra_key = prefix + "_extra_state"
        if extra_key not in state_dict:
            state_dict[extra_key] = self.get_extra_state()
        mean_state = state_dict[extra_key]
        if (
            not local_metadata.get("assign_to_params_buffers", False)
            and isinstance(mean_state, torch.Tensor)
            and mean_state.numel() > 0
        ):
            parameter = next(self.parameters(), None)
            if parameter is not None:
                state_dict[extra_key] = mean_state.to(parameter)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def __repr__(self):
        parameter_string = "\n".join([str(par) for par in self.__dict__.items()])
        return parameter_string


class QVAE(AutoEncoderBase):
    """
    Quantum Variational Autoencoder integrated into AutoEncoderBase framework.

    Args:
        input_dimension (int or list of int): Dimensionality of input features.
        activation_fct (callable, optional): Activation function for hidden layers.
        config (object): Configuration with ``num_latent_units`` (int),
            ``loss_type`` (``'bernoulli'`` or ``'mse'``), ``dist_beta``
            (float), ``kl_beta`` (float), and ``weight_decay`` (float).
        encoder (nn.Module, optional): Pre-created encoder. Created by the
            subclass factory when omitted.
        decoder (nn.Module, optional): Pre-created decoder. Created by the
            subclass factory when omitted.
        bm (nn.Module, optional): Pre-created Boltzmann machine. Created by the
            subclass factory when omitted.
        sampler (object, optional): Pre-created sampler. Created by the subclass
            factory when omitted.
        sampler_type (str): Type of sampler for BM ('sa' or 'cim').
    """

    def __init__(
        self,
        input_dimension,
        activation_fct,
        config,
        encoder=None,
        decoder=None,
        bm=None,
        sampler=None,
        sampler_type=None,
    ):
        super().__init__(input_dimension, activation_fct, config)
        self._model_type = "QVAE"  # for identification, can be used in ModelTuner
        self.sampler_type = sampler_type or getattr(self.config, "sampler_type", "sa")

        # Parameters from config
        for attr in ("dist_beta", "kl_beta", "weight_decay"):
            if not hasattr(self.config, attr):
                raise ValueError(f"Config must define {attr}.")
        validate_smoothing_beta(self.config.dist_beta)
        self.dist_beta = self.config.dist_beta
        self.kl_beta = _validate_non_negative_real(
            self.config.kl_beta, "config.kl_beta"
        )
        self.weight_decay = _validate_non_negative_real(
            self.config.weight_decay, "config.weight_decay"
        )

        # Explicitly supplied components take precedence over subclass factories.
        self.encoder = encoder
        self.decoder = decoder
        self.bm = bm
        self.sampler = sampler

        # Bernoulli reconstruction bias is model state, but not a trainable parameter.
        self.register_buffer("_train_bias", torch.zeros(self._input_dimension))
        self.last_recon_loss = None
        self.last_kl_loss = None
        self.create_networks()

    def create_networks(self):
        """Create components that were not supplied to the constructor."""
        if self.encoder is None:
            self.encoder = self._create_encoder()
        if self.decoder is None:
            self.decoder = self._create_decoder()
        if self.bm is None:
            self.bm = self._create_bm()
        if self.sampler is None:
            self.sampler = self._create_sampler(self.sampler_type)
        if self._dataset_mean is not None:
            self.set_train_bias(self._dataset_mean)

    # -------- Abstract methods for subclasses --------
    @abc.abstractmethod
    def _create_encoder(self):
        pass

    @abc.abstractmethod
    def _create_decoder(self):
        pass

    @abc.abstractmethod
    def _create_bm(self):
        pass

    def energy(self, x, loss_type=None):
        """Compute the Boltzmann-machine energy for each input sample.

        Args:
            x (torch.Tensor): Input samples with the input feature dimension.
            loss_type (str, optional): Loss type to validate against the model
                configuration. Defaults to the configured loss type.

        Returns:
            torch.Tensor: One energy value per input sample.
        """
        configured_loss_type = self.config.loss_type
        if loss_type is not None and loss_type != configured_loss_type:
            raise ValueError("loss_type must match model.config.loss_type")

        x = x.view(-1, self._input_dimension)
        if configured_loss_type == "bernoulli":
            if self._dataset_mean is not None:
                x = x - torch.as_tensor(
                    self._dataset_mean, dtype=x.dtype, device=x.device
                )
        elif configured_loss_type != "mse":
            raise ValueError(f"Unsupported loss type: {configured_loss_type}")

        q = self.encoder(x)
        return self.bm((q > 0).to(dtype=q.dtype))

    @abc.abstractmethod
    def _create_sampler(self, sampler_type):
        pass

    # -------- Public methods --------
    def set_train_bias(self, mean):
        """Compute train bias from dataset mean for Bernoulli reconstruction."""
        if mean is None:
            raise TypeError("Dataset mean for train bias must not be None.")
        validated_mean = self._validate_feature_mean(mean, "Dataset mean")
        mean_tensor = validated_mean.to(
            dtype=self._train_bias.dtype,
            device=self._train_bias.device,
        )
        if not bool(torch.isfinite(mean_tensor).all().item()):
            raise ValueError(
                "Dataset mean overflows to a non-finite value in train bias precision."
            )
        if mean_tensor.numel() == 1:
            mean_tensor = mean_tensor.reshape(()).expand(self._input_dimension)
        clipped_mean = torch.clamp(mean_tensor, 0.001, 0.999).detach()
        self._train_bias.copy_(-torch.log(1 / clipped_mean - 1))

    def forward(self, x):
        """
        Forward pass through the QVAE.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            tuple: Reconstructed logits, posterior distribution, encoder logits,
                and reparameterized latent sample.
        """
        x = x.view(-1, self._input_dimension)

        # For Bernoulli data, we optionally subtract dataset mean
        if self.config.loss_type == "bernoulli":
            encoder_x = x
            if self._dataset_mean is not None:
                encoder_x = encoder_x - torch.as_tensor(
                    self._dataset_mean,
                    dtype=x.dtype,
                    device=x.device,
                )
        elif self.config.loss_type == "mse":
            encoder_x = x
        else:
            raise ValueError(f"Unsupported loss type: {self.config.loss_type}")

        q = self.encoder(encoder_x)  # encoder must implement forward
        posterior, zeta = self.posterior(q, self.dist_beta)

        recon_x = self.decoder(zeta)  # decoder must implement forward

        # Add Bernoulli bias if needed
        if self.config.loss_type == "bernoulli":
            recon_x = recon_x + self._train_bias

        return recon_x, posterior, q, zeta

    def _validate_latent_logits(self, q_logits, name="q_logits"):
        """Validate a 2-D non-empty latent logit tensor."""
        if not isinstance(q_logits, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(q_logits).__name__}."
            )
        if not _is_real_numeric_tensor(q_logits):
            raise TypeError(
                f"{name} must be a real numeric tensor, got dtype {q_logits.dtype}."
            )
        if q_logits.ndim != 2:
            raise ValueError(
                f"{name} must be a 2-D tensor of shape "
                f"(batch_size, {self._latent_dimensions}), got shape {tuple(q_logits.shape)}."
            )
        if q_logits.size(0) == 0:
            raise ValueError(f"{name} must have a non-empty batch dimension.")
        if q_logits.size(1) != self._latent_dimensions:
            raise ValueError(
                f"{name} latent dimension must match {self._latent_dimensions}, "
                f"got {q_logits.size(1)}."
            )
        return q_logits

    def _validate_loss_inputs(self, x, recon_x, posterior):
        """Validate batch/feature shapes for ``QVAE.loss`` and return flattened ``x``."""
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}.")
        if not isinstance(recon_x, torch.Tensor):
            raise TypeError(
                f"recon_x must be a torch.Tensor, got {type(recon_x).__name__}."
            )
        if x.ndim < 2:
            raise ValueError(
                f"x must have at least 2 dimensions (batch_size, ...), "
                f"got shape {tuple(x.shape)}."
            )
        batch_size = x.size(0)
        if batch_size == 0:
            raise ValueError("x must have a non-empty batch dimension.")
        if math.prod(x.shape[1:]) != self._input_dimension:
            raise ValueError(
                f"x feature count must match input_dimension {self._input_dimension}, "
                f"got shape {tuple(x.shape)}."
            )
        expected_recon_shape = (batch_size, self._input_dimension)
        if recon_x.ndim != 2 or tuple(recon_x.shape) != expected_recon_shape:
            raise ValueError(
                f"recon_x must have shape {expected_recon_shape}, "
                f"got {tuple(recon_x.shape)}."
            )
        if (
            posterior is None
            or not hasattr(posterior, "logit_mu")
            or not callable(getattr(posterior, "entropy", None))
        ):
            raise TypeError(
                "posterior must provide a logit_mu tensor and an entropy() method."
            )
        logit_mu = self._validate_latent_logits(
            posterior.logit_mu, "posterior.logit_mu"
        )
        if logit_mu.size(0) != batch_size:
            raise ValueError(
                f"posterior batch size ({logit_mu.size(0)}) must match "
                f"x batch size ({batch_size})."
            )
        return x.reshape(batch_size, self._input_dimension)

    def loss(self, x, recon_x, posterior):
        """Compute reconstruction + weighted KL gradient surrogate + weight decay.

        The surrogate value is not a normalized KL divergence or negative ELBO.
        It can be negative; compare reconstruction metrics separately.

        Store the current batch's unweighted reconstruction and KL terms in
        ``last_recon_loss`` and ``last_kl_loss`` as detached scalar tensors for
        logging. The returned total loss remains differentiable.

        Args:
            x (torch.Tensor): Input tensor (batch_size, input_dim).
            recon_x (torch.Tensor): Reconstructed logits (batch_size, input_dim).
            posterior (MixtureGeneric): Posterior distribution object.

        Returns:
            torch.Tensor: Total loss scalar.

        Raises:
            TypeError: If tensor/posterior inputs or scalar weights have invalid types.
            ValueError: If loss_type is unsupported, weights are invalid, or batch/feature
                shapes are empty or mismatched.
        """
        loss_type = _validate_loss_type(self.config.loss_type)
        kl_beta = _validate_non_negative_real(self.kl_beta, "kl_beta")
        x_flat = self._validate_loss_inputs(x, recon_x, posterior)

        if loss_type == "mse":
            recon_loss = F.mse_loss(
                recon_x, x_flat, reduction="sum"
            ) / x_flat.size(0)
        else:  # bernoulli
            # recon_loss = F.binary_cross_entropy_with_logits(
            #     recon_x,
            #     x.view(-1, self._input_dimension),
            #     reduction='sum'
            # ) / x.size(0)
            output_dist = FactorialBernoulliUtil(recon_x)
            recon_loss = -output_dist.log_prob_per_var(x_flat).sum(dim=1).mean()

        # KL gradient surrogate; its scalar value is not a normalized divergence.
        kl_loss = self._kl_dist_from(posterior).mean()

        # Weight decay
        wd_loss = self._weight_decay_loss()

        # Total loss
        total_loss = recon_loss + kl_beta * kl_loss + wd_loss
        self.last_recon_loss = recon_loss.detach()
        self.last_kl_loss = kl_loss.detach()
        return total_loss

    def bm_loss(self, q, bm_weight_decay=0.0):
        """Compute BM loss for updating BM parameters separately.

        Args:
            q (torch.Tensor): Encoder output logits (batch_size, latent_dim).
                Must be detached to prevent gradients flowing to encoder.

            bm_weight_decay (float, optional): L2 regularization coefficient for BM parameters.

        Returns:
            torch.Tensor: BM loss scalar.
        """
        self._validate_latent_logits(q, "q")
        bm_weight_decay = _validate_non_negative_real(
            bm_weight_decay, "bm_weight_decay"
        )
        # Use hard binary samples from q (threshold 0) or sampling from sigmoid(q)
        # positive_state = (q.detach() > 0).float()
        # loss = self.bm.objective(positive_state, self.bm.sample(self.sampler))
        # Alternatively, use the probabilities from sigmoid(q) for a softer loss signal to BM
        loss = self.bm.objective(
            torch.sigmoid(q.detach()), self.bm.sample(self.sampler)
        )
        if bm_weight_decay > 0:
            if hasattr(self.bm, "quadratic_coef"):
                loss += bm_weight_decay * torch.sum(self.bm.quadratic_coef**2)
            if hasattr(self.bm, "linear_bias"):
                loss += bm_weight_decay * 0.5 * torch.sum(self.bm.linear_bias**2)
        return loss

    def posterior(self, q_logits, beta):
        """Compute posterior distribution and reparameterized sample.

        Args:
            q_logits (torch.Tensor): Encoder output logits (batch_size, latent_dim).
            beta (float): Mixture parameter for MixtureGeneric.

        Returns:
            tuple: Posterior distribution and reparameterized latent sample.
        """
        self._validate_latent_logits(q_logits, "q_logits")
        validate_smoothing_beta(beta)
        posterior_dist = MixtureGeneric(q_logits, beta)
        zeta = posterior_dist.reparameterize(self.training)
        return posterior_dist, zeta

    def _kl_dist_from(self, posterior):
        """Compute the legacy KL gradient surrogate, which can be negative.

        Negative-phase energy supplies a training gradient, not log Z. This
        value must not be interpreted as a normalized KL divergence.

        Args:
            posterior (MixtureGeneric): Posterior distribution.

        Returns:
            torch.Tensor: Batch-mean energy difference minus each posterior entropy.
        """
        entropy = torch.sum(posterior.entropy(), dim=1)
        logit_q = posterior.logit_mu
        cross_entropy = self._cross_entropy(logit_q)
        return cross_entropy - entropy

    def _cross_entropy(self, logit_q):
        """Compute the positive-minus-negative energy training surrogate.

        Args:
            logit_q (torch.Tensor): Logits from encoder (batch_size, latent_dim).

        Returns:
            torch.Tensor: Scalar batch-mean energy difference, without log Z.
        """
        q_prob = torch.sigmoid(logit_q)
        positive = self.bm(q_prob).mean()
        neg_samples = self.bm.sample(self.sampler)
        negative = self.bm(neg_samples).mean()
        return positive - negative

    def _weight_decay_loss(self):
        """Compute L2 regularization on BM parameters.

        Returns:
            torch.Tensor: Weight decay loss scalar.
        """
        weight_decay = _validate_non_negative_real(
            self.weight_decay, "weight_decay"
        )
        wd = 0.0
        if hasattr(self.bm, "quadratic_coef"):
            wd += weight_decay * torch.sum(self.bm.quadratic_coef**2)
        if hasattr(self.bm, "linear_bias"):
            wd += weight_decay * 0.5 * torch.sum(self.bm.linear_bias**2)
        return wd
