"""QVAE representation regression tests.

``AutoEncoderBase`` used to override ``__repr__`` with a join over
``self.__dict__.items()``, printing raw instance-dict tuples instead of the
``nn.Module`` structure. These tests pin the fixed behavior: the default
``nn.Module`` repr must surface the class name and its submodules, and must
not leak instance-dict noise.
"""

import sys
import os
import types
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from kaiwu.torch_plugin import RestrictedBoltzmannMachine
from kaiwu.torch_plugin.quantum_ai.qvae import QVAE


class DummyEncoder(torch.nn.Module):
    """Return deterministic latent logits for QVAE tests."""

    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim

    def forward(self, x):
        return torch.ones(x.size(0), self.latent_dim, device=x.device, dtype=x.dtype)


class DummyDecoder(torch.nn.Module):
    """Return zero reconstruction logits with the requested input dimension."""

    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, z):
        return torch.zeros(z.size(0), self.input_dim, device=z.device, dtype=z.dtype)


class DummySampler:
    """Return a deterministic set of binary BM samples."""

    def solve(self, ising_matrix):
        return np.zeros((2, ising_matrix.shape[0]), dtype=np.float32)


class DummyQVAE(QVAE):
    """QVAE test subclass using the supplied components."""

    def _create_encoder(self):
        return self.encoder

    def _create_decoder(self):
        return self.decoder

    def _create_bm(self):
        return self.bm

    def _create_sampler(self, sampler_type):
        del sampler_type
        return self.sampler


class TestQVAERepresentation(unittest.TestCase):
    """repr(QVAE) shows the module structure instead of instance-dict noise."""

    def setUp(self):
        self.input_dim = 8
        self.latent_dim = 4
        self.config = types.SimpleNamespace(
            num_latent_units=self.latent_dim,
            loss_type="bernoulli",
            dist_beta=1.0,
            kl_beta=1e-6,
            weight_decay=0.01,
        )
        self.qvae = DummyQVAE(
            input_dimension=self.input_dim,
            activation_fct=None,
            config=self.config,
            encoder=DummyEncoder(self.latent_dim),
            decoder=DummyDecoder(self.input_dim),
            bm=RestrictedBoltzmannMachine(2, 2),
            sampler=DummySampler(),
        )

    def test_repr_starts_with_class_name_and_lists_submodules(self):
        """The default nn.Module repr keeps the class header and children."""
        text = repr(self.qvae)

        self.assertTrue(text.startswith("DummyQVAE("))
        self.assertIn("(encoder):", text)
        self.assertIn("(decoder):", text)
        self.assertIn("(bm):", text)
        self.assertIn("RestrictedBoltzmannMachine(", text)

    def test_repr_does_not_leak_instance_dict_items(self):
        """Instance-dict tuples no longer appear in the repr output."""
        text = repr(self.qvae)

        self.assertNotIn("_model_type", text)
        self.assertNotIn("('encoder'", text)


if __name__ == "__main__":
    unittest.main()
