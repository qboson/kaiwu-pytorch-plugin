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
from contextlib import nullcontext
import logging

import torch
from torch import nn
import torch.nn.functional as F

from ..bm.full_boltzmann_machine import BoltzmannMachine
from ..bm.restricted_boltzmann_machine import RestrictedBoltzmannMachine
from .qvae_dist_util import MixtureGeneric, FactorialBernoulliUtil

logger = logging.getLogger(__name__)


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

        # Validate and normalize input dimension
        if isinstance(input_dimension, list):
            assert (
                len(input_dimension) > 0
            ), "Input dimension not defined, needed for model structure"
        else:
            assert (
                input_dimension > 0
            ), "Input dimension not defined, needed for model structure"
            input_dimension = [input_dimension]  # wrap in list for consistent handling

        assert config is not None, "Config not defined"
        assert (
            config.num_latent_units is not None and config.num_latent_units > 0
        ), "Latent dimension must be >0"
        assert hasattr(
            config, "loss_type"
        ), "Config must contain loss_type (e.g., 'bernoulli' or 'mse')"

        self._model_type = None
        self.config = config
        self._latent_dimensions = config.num_latent_units
        self._input_dimension = input_dimension[0]  # single input dimension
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

    def set_dataset_mean(self, mean):
        """
        Set nontrainable dataset statistics for encoder centering.

        Args:
            mean (torch.Tensor or scalar): Mean of the training data. ``None``
                disables centering. The mean is included in model checkpoints.
        """
        self.register_buffer(
            "_dataset_mean",
            None if mean is None else torch.as_tensor(mean).detach().clone(),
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
        self.set_dataset_mean(None if state.numel() == 0 else state)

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
        self.dist_beta = self.config.dist_beta
        self.kl_beta = self.config.kl_beta
        self.weight_decay = self.config.weight_decay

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
        mean = torch.as_tensor(
            mean,
            dtype=self._train_bias.dtype,
            device=self._train_bias.device,
        )
        if mean.numel() == 1:
            mean = mean.expand(self._input_dimension)
        elif mean.numel() != self._input_dimension:
            raise ValueError(
                "Dataset mean must be a scalar or match the input dimension."
            )
        clipped_mean = torch.clamp(mean.reshape(-1), 0.001, 0.999).detach()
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
        posterior, zeta = self.posterior(q, self.config.dist_beta)

        recon_x = self.decoder(zeta)  # decoder must implement forward

        # Add Bernoulli bias if needed
        if self.config.loss_type == "bernoulli":
            recon_x = recon_x + self._train_bias

        return recon_x, posterior, q, zeta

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
            q (torch.Tensor): Encoder logits (batch_size, latent_dim).
            zeta (torch.Tensor): Latent sample (batch_size, latent_dim).

        Returns:
            torch.Tensor: Total loss scalar.

        Raises:
            ValueError: If loss_type is not supported.
        """
        x_flat = x.reshape(-1, self._input_dimension)
        if self.config.loss_type == "mse":
            recon_loss = F.mse_loss(
                recon_x, x_flat, reduction="sum"
            ) / x_flat.size(0)
        elif self.config.loss_type == "bernoulli":  # bernoulli
            # recon_loss = F.binary_cross_entropy_with_logits(
            #     recon_x,
            #     x.view(-1, self._input_dimension),
            #     reduction='sum'
            # ) / x.size(0)
            output_dist = FactorialBernoulliUtil(recon_x)
            recon_loss = -output_dist.log_prob_per_var(x_flat).sum(dim=1).mean()
        else:
            raise ValueError(f"Unsupported loss type: {self.config.loss_type}")

        # KL gradient surrogate; its scalar value is not a normalized divergence.
        if type(self)._kl_dist_from is QVAE._kl_dist_from and "_kl_dist_from" not in self.__dict__:
            kl_loss = self._kl_dist_from(posterior, reduce=True)
        else:
            kl_loss = self._kl_dist_from(posterior).mean()

        # Weight decay
        wd_loss = self._weight_decay_loss()

        # Total loss
        total_loss = recon_loss + self.kl_beta * kl_loss + wd_loss
        self.last_recon_loss = recon_loss.detach()
        self.last_kl_loss = kl_loss.detach()
        return total_loss

    def bm_loss(self, q, bm_weight_decay=0.0):
        """Compute BM loss for updating BM parameters separately.

        With the built-in FP32 BM and RBM on CPU or CUDA, use FP32 for
        the soft states and objective given FP16, BF16 or FP32 logits.

        Args:
            q (torch.Tensor): Encoder output logits (batch_size, latent_dim).
                Detached here to prevent gradients flowing to the encoder.

            bm_weight_decay (float, optional): L2 regularization coefficient for BM parameters.

        Returns:
            torch.Tensor: BM loss scalar.
        """
        logits = q.detach()
        precision = nullcontext()
        if self._fp32_prior(logits) and logits.dtype in (
            torch.float16, torch.bfloat16, torch.float32
        ):
            # Rounding either the probabilities or the phase products can
            # reverse a small difference between the two phase means.
            logits = logits.float()
            precision = torch.autocast(logits.device.type, enabled=False)

        positive = torch.sigmoid(logits)
        negative = self.bm.sample(self.sampler)
        with precision:
            loss = self.bm.objective(positive, negative)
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
        posterior_dist = MixtureGeneric(q_logits, beta)
        zeta = posterior_dist.reparameterize(self.training)
        return posterior_dist, zeta

    def _kl_dist_from(self, posterior, *, reduce=False):
        """Compute the legacy KL gradient surrogate, which can be negative.

        Negative-phase energy supplies a training gradient, not log Z. This
        value must not be interpreted as a normalized KL divergence.
        For the built-in posterior and FP32 prior on CPU or CUDA, evaluate
        both terms with FP32 logits even for a half-precision encoder output.

        Args:
            posterior (MixtureGeneric): Posterior distribution.
            reduce (bool): Return the batch mean instead of individual terms.

        Returns:
            torch.Tensor: Batch-mean energy difference minus each posterior entropy,
                averaged if requested.
        """
        logit_q = posterior.logit_mu
        builtin = (
            type(posterior) in (FactorialBernoulliUtil, MixtureGeneric)
            and "entropy" not in posterior.__dict__
            and self._fp32_prior(logit_q)
            and logit_q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )
        if builtin:
            logit_q = logit_q.float()
            # Use the less likely outcome in both terms. At logit 17 the
            # probability of one rounds to 1 in FP32, losing its derivative.
            tail = torch.where(logit_q > 0, -logit_q, logit_q)
            prob = torch.sigmoid(tail)
            # BCE has the right derivative through its target, with exactly
            # zero direct logit derivative at this probability. Its value can
            # lose the entire entropy on negative logits, so evaluate the
            # same expression without subtracting two large terms.
            bce = F.binary_cross_entropy_with_logits(tail, prob, reduction="none")
            value = F.softplus(tail.detach()) - tail.detach() * prob.detach()
            entropy = (value + (bce - bce.detach())).sum(dim=1)
        else:
            entropy = posterior.entropy().sum(dim=1)
        cross_entropy = self._cross_entropy(logit_q)
        if reduce and builtin and getattr(cross_entropy, "ndim", None) == 0:
            # Broadcasting the scalar and averaging it again can make its
            # backward multiplier differ from one for uneven batch sizes.
            return cross_entropy - entropy.mean()
        values = cross_entropy - entropy
        return values.mean() if reduce else values

    def _fp32_prior(self, logits):
        """Whether the built-in prior uses FP32 parameters on CPU or CUDA."""
        return (
            type(self.bm) in (BoltzmannMachine, RestrictedBoltzmannMachine)
            and self.bm.linear_bias.dtype == self.bm.quadratic_coef.dtype == torch.float32
            and logits.device.type in ("cpu", "cuda")
        )

    def _kl_phase_energy(self, states):
        """Keep a rounded prior field from reversing the encoder gradient."""
        if states.dtype == torch.float32 and self._fp32_prior(states):
            with torch.autocast(states.device.type, enabled=False):
                return self.bm(states).mean()
        return self.bm(states).mean()

    def _cross_entropy(self, logit_q):
        """Compute the positive-minus-negative energy training surrogate.

        Args:
            logit_q (torch.Tensor): Logits from encoder (batch_size, latent_dim).

        Returns:
            torch.Tensor: Scalar batch-mean energy difference, without log Z.
        """
        if logit_q.dtype == torch.float32 and self._fp32_prior(logit_q):
            # Even if 1 - prob rounds to one, its derivative still flows
            # through the small complementary probability.
            positive_logit = logit_q > 0
            prob = torch.sigmoid(torch.where(positive_logit, -logit_q, logit_q))
            q_prob = torch.where(positive_logit, 1 - prob, prob)
        else:
            q_prob = torch.sigmoid(logit_q)
        positive = self._kl_phase_energy(q_prob)
        neg_samples = self.bm.sample(self.sampler)
        negative = self._kl_phase_energy(neg_samples)
        return positive - negative

    def _weight_decay_loss(self):
        """Compute L2 regularization on BM parameters.

        Returns:
            torch.Tensor: Weight decay loss scalar.
        """
        wd = 0.0
        if hasattr(self.bm, "quadratic_coef"):
            wd += self.weight_decay * torch.sum(self.bm.quadratic_coef**2)
        if hasattr(self.bm, "linear_bias"):
            wd += self.weight_decay * 0.5 * torch.sum(self.bm.linear_bias**2)
        return wd
