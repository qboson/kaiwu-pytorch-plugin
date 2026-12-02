# -*- coding: utf-8 -*-
"""Unit tests for ClassificationRBM (exact posterior, hybrid training, generation)."""

import itertools
import os
import sys
import unittest

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch

src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
sys.path.insert(0, src_root)

import kaiwu

# Prepend local src so new modules are always resolved from local workspace
kaiwu.__path__ = [os.path.join(src_root, "kaiwu")] + list(kaiwu.__path__)

for module_name in list(sys.modules):
    if module_name == "kaiwu.torch_plugin" or module_name.startswith(
        "kaiwu.torch_plugin."
    ):
        del sys.modules[module_name]
if hasattr(kaiwu, "torch_plugin"):
    delattr(kaiwu, "torch_plugin")

from kaiwu.torch_plugin.class_rbm import ClassificationRBM


class TestClassificationRBM(unittest.TestCase):
    """Mathematical and end-to-end verification of ClassificationRBM."""

    def test_exact_posterior_matches_brute_force_joint_enumeration(self):
        """predict_proba(v) should match exact brute-force sum over all h states."""
        torch.manual_seed(0)
        model = ClassificationRBM(
            num_visible=4,
            num_hidden=5,
            num_classes=3,
            device=torch.device("cpu"),
        )
        with torch.no_grad():
            model.visible_weights.mul_(50.0)
            model.class_weights.mul_(50.0)
            model.visible_bias.copy_(torch.tensor([0.3, -0.2, 0.5, -0.1]))
            model.class_bias.copy_(torch.tensor([0.2, -0.4, 0.1]))
            model.hidden_bias.copy_(torch.tensor([0.1, -0.3, 0.2, 0.0, -0.2]))

        visible = torch.tensor(
            [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 1.0]], dtype=torch.float32
        )
        actual_probs = model.predict_proba(visible)

        all_h = torch.tensor(
            list(itertools.product([0.0, 1.0], repeat=model.num_hidden)),
            dtype=torch.float32,
        )
        expected_probs = []
        with torch.no_grad():
            for row in visible:
                v_rep = row.unsqueeze(0).expand(len(all_h), -1)
                log_unnorm = []
                for cls_idx in range(model.num_classes):
                    y_rep = torch.full((len(all_h),), cls_idx, dtype=torch.long)
                    energies = model.energy(v_rep, y_rep, all_h)
                    log_unnorm.append(torch.logsumexp(-energies, dim=0))
                log_unnorm_t = torch.stack(log_unnorm)
                expected_probs.append(torch.softmax(log_unnorm_t, dim=0))

        torch.testing.assert_close(
            actual_probs, torch.stack(expected_probs), atol=1e-5, rtol=1e-5
        )

    def test_hybrid_training_achieves_high_accuracy_on_digits(self):
        """Hybrid discriminative + generative training should exceed 90% on digits."""
        digits = load_digits()
        x = (digits.data / 16.0).astype(np.float32)
        y = digits.target.astype(np.int64)
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.25, random_state=42, stratify=y
        )

        torch.manual_seed(42)
        model = ClassificationRBM(
            num_visible=64,
            num_hidden=64,
            num_classes=10,
            device=torch.device("cpu"),
        )
        opt = torch.optim.Adam(model.parameters(), lr=0.02)

        x_tr_t = torch.from_numpy(x_train)
        y_tr_t = torch.from_numpy(y_train)
        x_te_t = torch.from_numpy(x_test)
        y_te_t = torch.from_numpy(y_test)

        batch_size = 64
        for epoch in range(25):
            perm = torch.randperm(len(x_tr_t))
            for start in range(0, len(x_tr_t), batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                loss = model.hybrid_loss(
                    x_tr_t[idx],
                    y_tr_t[idx],
                    gen_weight=0.05,
                    k_steps=1,
                    seed=epoch * 100 + start,
                )
                loss.backward()
                opt.step()

        with torch.no_grad():
            preds = model.predict(x_te_t)
            acc = float((preds == y_te_t).float().mean().item())
        self.assertGreater(acc, 0.90)

    def test_class_conditional_generation_matches_target_class(self):
        """Samples generated for a target class should classify as that class."""
        torch.manual_seed(7)
        prototypes = torch.tensor(
            [
                [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            ],
            dtype=torch.float32,
        )
        x = prototypes.repeat(32, 1)
        y = torch.tensor([0, 1], dtype=torch.long).repeat(32)

        model = ClassificationRBM(
            num_visible=6,
            num_hidden=6,
            num_classes=2,
            device=torch.device("cpu"),
        )
        opt = torch.optim.Adam(model.parameters(), lr=0.05)

        for step in range(80):
            opt.zero_grad()
            loss = model.hybrid_loss(x, y, gen_weight=0.5, k_steps=2, seed=step)
            loss.backward()
            opt.step()

        target_classes = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
        generated = model.generate_from_class(
            target_classes, num_steps=40, return_probs=True, seed=0
        )
        self.assertEqual(generated.shape, (6, 6))
        self.assertTrue(torch.all((generated >= 0.0) & (generated <= 1.0)))

        predicted = model.predict(generated)
        torch.testing.assert_close(predicted, target_classes)

    def test_validation_errors(self):
        """Invalid dimensions, weights, and labels should raise ValueError."""
        with self.assertRaises(ValueError):
            ClassificationRBM(num_visible=0, num_hidden=4, num_classes=2)
        with self.assertRaises(ValueError):
            ClassificationRBM(num_visible=4, num_hidden=0, num_classes=2)
        with self.assertRaises(ValueError):
            ClassificationRBM(num_visible=4, num_hidden=4, num_classes=1)

        model = ClassificationRBM(
            num_visible=4, num_hidden=3, num_classes=2, device=torch.device("cpu")
        )
        x = torch.zeros((2, 4))
        y = torch.tensor([0, 1])

        with self.assertRaises(ValueError):
            model.generative_cd_loss(x, y, k_steps=0)
        with self.assertRaises(ValueError):
            model.hybrid_loss(x, y, gen_weight=-0.1)
        with self.assertRaises(ValueError):
            model.generate_from_class(torch.tensor([0]), num_steps=0)
        with self.assertRaises(ValueError):
            model.generate_from_class(torch.tensor([], dtype=torch.long))
        with self.assertRaises(ValueError):
            model.generate_from_class(torch.tensor([2]))


if __name__ == "__main__":
    unittest.main()