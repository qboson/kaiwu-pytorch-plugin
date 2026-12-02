# -*- coding: utf-8 -*-
"""Unit tests for ConditionalRBM (exact free energy, sequence learning, rollout)."""

import itertools
import os
import sys
import unittest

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

from kaiwu.torch_plugin.crbm import ConditionalRBM


class TestConditionalRBM(unittest.TestCase):
    """Verify exact conditional free energy and temporal sequence modeling."""

    def test_conditional_free_energy_matches_brute_force_marginalization(self):
        """free_energy(v, hist) should equal -log sum_h exp(-E(v, h | hist))."""
        torch.manual_seed(0)
        crbm = ConditionalRBM(
            num_visible=4,
            num_hidden=5,
            history_steps=2,
            device=torch.device("cpu"),
        )
        with torch.no_grad():
            crbm.visible_weights.mul_(40.0)
            crbm.history_to_visible.mul_(40.0)
            crbm.history_to_hidden.mul_(40.0)
            crbm.visible_bias.copy_(torch.tensor([0.2, -0.3, 0.4, -0.1]))
            crbm.hidden_bias.copy_(torch.tensor([0.1, -0.2, 0.3, 0.0, -0.4]))

        visible = torch.tensor(
            [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 1.0]], dtype=torch.float32
        )
        history = torch.tensor(
            [
                [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]],
                [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
        )
        actual_fe = crbm.free_energy(visible, history)

        all_h = torch.tensor(
            list(itertools.product([0.0, 1.0], repeat=crbm.num_hidden)),
            dtype=torch.float32,
        )
        expected_fe = []
        with torch.no_grad():
            for idx in range(len(visible)):
                v_rep = visible[idx].unsqueeze(0).expand(len(all_h), -1)
                h_hist_rep = history[idx].unsqueeze(0).expand(len(all_h), -1, -1)
                energies = crbm.energy(v_rep, all_h, h_hist_rep)
                expected_fe.append(-torch.logsumexp(-energies, dim=0))

        torch.testing.assert_close(
            actual_fe, torch.stack(expected_fe), atol=1e-5, rtol=1e-5
        )

    def test_cyclic_sequence_prediction_and_autoregressive_rollout(self):
        """CRBM should learn a 4-step cyclic shift sequence and roll out accurately."""
        torch.manual_seed(42)
        cycle = torch.eye(4, dtype=torch.float32)  # 4 distinct one-hot frames
        # Build (history=[frame_{t-2}, frame_{t-1}], target=frame_t) windows
        histories = []
        targets = []
        for t in range(4):
            h_win = torch.stack([cycle[(t - 2) % 4], cycle[(t - 1) % 4]], dim=0)
            histories.append(h_win)
            targets.append(cycle[t])
        hist_batch = torch.stack(histories, dim=0).repeat(16, 1, 1)
        targ_batch = torch.stack(targets, dim=0).repeat(16, 1)

        crbm = ConditionalRBM(
            num_visible=4,
            num_hidden=8,
            history_steps=2,
            device=torch.device("cpu"),
        )
        opt = torch.optim.Adam(crbm.parameters(), lr=0.05)

        for step in range(100):
            opt.zero_grad()
            loss = crbm.cd_loss(targ_batch, hist_batch, k_steps=2, seed=step)
            loss.backward()
            opt.step()

        # Verify 1-step conditional prediction across all 4 windows
        base_hist = torch.stack(histories, dim=0)
        base_targ = torch.stack(targets, dim=0)
        preds = crbm.predict_next(base_hist, num_gibbs_steps=15, return_probs=True, seed=0)
        pred_bin = (preds >= 0.5).float()
        torch.testing.assert_close(pred_bin, base_targ)

        # Verify 8-step (2 full cycles) autoregressive rollout from [frame 2, frame 3]
        seed_hist = torch.stack([cycle[2], cycle[3]], dim=0).unsqueeze(0)
        rolled = crbm.rollout(seed_hist, num_future_steps=8, num_gibbs_steps=15, seed=0)
        self.assertEqual(rolled.shape, (1, 8, 4))
        expected_roll = cycle.repeat(2, 1).unsqueeze(0)
        torch.testing.assert_close((rolled >= 0.5).float(), expected_roll)

    def test_validation_errors(self):
        """Invalid constructor arguments and shapes should raise ValueError."""
        with self.assertRaises(ValueError):
            ConditionalRBM(num_visible=0, num_hidden=4, history_steps=2)
        with self.assertRaises(ValueError):
            ConditionalRBM(num_visible=4, num_hidden=0, history_steps=2)
        with self.assertRaises(ValueError):
            ConditionalRBM(num_visible=4, num_hidden=4, history_steps=0)

        crbm = ConditionalRBM(
            num_visible=4, num_hidden=3, history_steps=2, device=torch.device("cpu")
        )
        v = torch.zeros((2, 4))
        good_h = torch.zeros((2, 2, 4))

        with self.assertRaises(ValueError):
            crbm.free_energy(v, torch.zeros((2, 3, 4)))
        with self.assertRaises(ValueError):
            crbm.free_energy(v, torch.zeros((2, 5)))
        with self.assertRaises(ValueError):
            crbm.free_energy(v, torch.zeros((2,)))
        with self.assertRaises(ValueError):
            crbm.cd_loss(v, good_h, k_steps=0)
        with self.assertRaises(ValueError):
            crbm.predict_next(good_h, num_gibbs_steps=0)
        with self.assertRaises(ValueError):
            crbm.rollout(good_h, num_future_steps=0)
        with self.assertRaises(ValueError):
            crbm.rollout(torch.zeros((2, 8)), num_future_steps=3)


if __name__ == "__main__":
    unittest.main()