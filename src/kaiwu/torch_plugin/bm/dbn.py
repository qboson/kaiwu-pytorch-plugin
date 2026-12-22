# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Deep Belief Network (DBN) model.

This module contains the DBN class and functions for training the DBN+model
or only the model. Training the DBN+model will save the likelihood values
and prediction accuracy during the training process.
"""
from numbers import Integral

import numpy as np
import torch
from torch import nn

from .restricted_boltzmann_machine import RestrictedBoltzmannMachine


# =================== Unsupervised DBN General Model =====================
class UnsupervisedDBN(nn.Module):
    """A general unsupervised Deep Belief Network (DBN) architecture.

    This model is a stack of Restricted Boltzmann Machines (RBMs).

    Args:
        hidden_layers_structure (list, optional): A list of integers
            representing the number of hidden units in each layer.
            Defaults to [100, 100].
    """

    def __init__(self, hidden_layers_structure=None):
        super().__init__()
        self.hidden_layers_structure = list(
            [100, 100] if hidden_layers_structure is None else hidden_layers_structure
        )
        if not self.hidden_layers_structure:
            raise ValueError("at least one hidden layer is required")
        if any(
            not isinstance(size, Integral) or isinstance(size, bool) or size <= 0
            for size in self.hidden_layers_structure
        ):
            raise ValueError("hidden layer sizes must be positive integers")

        self.register_buffer(
            "_placement",
            torch.empty(0, device="cuda" if torch.cuda.is_available() else "cpu"),
            persistent=False,
        )

        self.rbm_layers = None
        self.input_dim = None
        self._is_trained = False

    @property
    def device(self):
        """Return the current layer device, including after ``module.to()``."""
        if self.rbm_layers:
            parameter = next(self.rbm_layers[0].parameters(), None)
            if parameter is not None:
                return parameter.device
        return self._placement.device

    @device.setter
    def device(self, device):
        """Keep explicit placement requests aligned with the child modules."""
        self.to(device=device)

    def create_rbm_layer(self, input_dim):
        """Creates the layers of RBMs for the DBN.

        Args:
            input_dim (int): The dimension of the input data (number of visible units).

        Returns:
            UnsupervisedDBN: The instance itself with the RBM layers created.
        """
        if (
            not isinstance(input_dim, Integral)
            or isinstance(input_dim, bool)
            or input_dim <= 0
        ):
            raise ValueError("input_dim must be a positive integer")
        parameter = next(self.parameters(), self._placement)
        device, dtype = parameter.device, parameter.dtype
        self.input_dim = input_dim
        self.rbm_layers = nn.ModuleList()

        current_dim = input_dim
        for n_hidden in self.hidden_layers_structure:
            rbm = RestrictedBoltzmannMachine(
                num_visible=current_dim,  # Number of visible units (feature dimension)
                num_hidden=n_hidden,  # Number of hidden units
                device=device,
            ).to(dtype=dtype)
            self.rbm_layers.append(rbm)
            current_dim = n_hidden

        self._is_trained = False
        return self

    def forward(self, data_in):
        """Performs a forward pass to transform the input data.

        Args:
            data_in (numpy.ndarray): The input data.

        Returns:
            numpy.ndarray: The transformed data after passing through all RBM layers.

        Raises:
            ValueError: If the model has not been built or trained yet.
        """
        if self.rbm_layers is None:
            raise ValueError("Model not built yet. Call create_rbm_layer first.")
        if not self._is_trained:
            raise ValueError(
                "Model not trained yet. Call mark_as_trained() after training."
            )

        data_in = np.asarray(data_in)
        if data_in.ndim != 2 or data_in.shape[1] != self.input_dim:
            raise ValueError(
                f"data_in must have shape (batch, {self.input_dim}), got {data_in.shape}"
            )
        for rbm in self.rbm_layers:
            with torch.no_grad():
                parameter = next(rbm.parameters())
                visible = torch.as_tensor(
                    data_in, dtype=parameter.dtype, device=parameter.device
                )
                hidden_output = torch.sigmoid(
                    visible @ rbm.quadratic_coef + rbm.hidden_bias
                )
                data_in = hidden_output.cpu().numpy()
        return data_in

    def transform(self, data_in):
        """An sklearn-compatible transform method.

        Args:
            data_in (numpy.ndarray): The input data.

        Returns:
            numpy.ndarray: The transformed data.
        """
        return self.forward(data_in)

    def reconstruct(self, data_in, layer_index=0):
        """Reconstructs the input from a specified RBM layer.

        Args:
            data_in (numpy.ndarray): The input data to be reconstructed.

            layer_index (int, optional): The index of the RBM layer to use for reconstruction.
                Defaults to 0.

        Returns:
            numpy.ndarray: The reconstructed data.

        Raises:
            ValueError: If the model has no RBM layers or the layer index is out of range.
        """
        if self.rbm_layers is None or len(self.rbm_layers) == 0:
            raise ValueError("No RBM layers found. Please fit the model first.")

        if not isinstance(layer_index, Integral) or isinstance(layer_index, bool):
            raise ValueError("layer_index must be an integer")
        if not -len(self.rbm_layers) <= layer_index < len(self.rbm_layers):
            raise ValueError(f"Layer index {layer_index} out of range.")

        rbm = self.rbm_layers[layer_index]
        return self.reconstruct_with_rbm(rbm, data_in)

    def mark_as_trained(self):
        """Marks the model as trained.

        Returns:
            UnsupervisedDBN: The instance itself.
        """
        self._is_trained = True
        return self

    def get_rbm_layer(self, index):
        """Gets the RBM layer at the specified index.

        Args:
            index (int): The index of the RBM layer.

        Returns:
            RestrictedBoltzmannMachine or None: The RBM layer if found, otherwise None.
        """
        if (
            self.rbm_layers is None
            or not isinstance(index, Integral)
            or isinstance(index, bool)
        ):
            return None
        if -len(self.rbm_layers) <= index < len(self.rbm_layers):
            return self.rbm_layers[index]
        return None

    @staticmethod
    def reconstruct_with_rbm(rbm, data_in, device=None):
        """Reconstructs data using a single RBM.

        Args:
            rbm (RestrictedBoltzmannMachine): The trained RBM model.

            data_in (numpy.ndarray): The input data.

            device (torch.device, optional): The device to perform computation on.
                If None, uses the RBM's device. Defaults to None.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: A tuple containing:
                - The reconstructed visible layer data.
                - The reconstruction error for each sample.
        """
        parameter = next(rbm.parameters(), None)
        if parameter is None:
            raise ValueError("RBM must have at least one parameter")

        if device is None:
            device = parameter.device
        if torch.empty(0, device=device).device != parameter.device:
            raise ValueError(
                "device must match the RBM parameter device; move the RBM first"
            )

        # Keep inputs aligned with the model precision.  FloatTensor would
        # silently force float32 and break double-precision RBMs.
        data_in = torch.as_tensor(
            data_in, dtype=parameter.dtype, device=torch.device(device)
        )
        if data_in.ndim != 2 or data_in.shape[1] != rbm.num_visible:
            raise ValueError(
                f"data_in must have shape (batch, {rbm.num_visible}), "
                f"got {tuple(data_in.shape)}"
            )

        with torch.no_grad():
            hidden_part = torch.sigmoid(
                data_in @ rbm.quadratic_coef + rbm.hidden_bias
            )

            # Reconstruct visible layer (using transposed weights)
            visible_recon = torch.sigmoid(
                torch.matmul(hidden_part, rbm.quadratic_coef.t())
                + rbm.linear_bias[: rbm.num_visible]
            )

            # Calculate reconstruction error
            recon_errors = (
                torch.mean((data_in - visible_recon) ** 2, dim=1).cpu().numpy()
            )

        return visible_recon.cpu().numpy(), recon_errors

    @property
    def num_layers(self):
        """Returns the number of RBM layers.

        Returns:
            int: The number of layers.
        """
        return len(self.rbm_layers) if self.rbm_layers is not None else 0

    @property
    def output_dim(self):
        """Returns the output dimension of the DBN.

        Returns:
            int: The dimension of the final hidden layer.
        """
        if self.rbm_layers:
            return self.rbm_layers[-1].num_hidden
        return self.input_dim
