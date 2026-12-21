"""CRBM exact marginal, NLL, and Gibbs stationarity tests."""
from __future__ import annotations

import unittest

import numpy as np

from gpu_forecasting.crbm import CRBM, HIDDEN_DIM, N_HIDDEN_STATES
from gpu_forecasting.encoding import gray_to_physical


def _hidden_table() -> np.ndarray:
    h = np.arange(N_HIDDEN_STATES, dtype=np.int64)[:, None]
    shifts = np.arange(HIDDEN_DIM, dtype=np.int64)[None, :]
    return ((h >> shifts) & 1).astype(np.float64)


def _softplus(x):
    return np.logaddexp(0.0, x)


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def brute_force_marginal(model: CRBM, condition: np.ndarray) -> np.ndarray:
    """Enumerate hidden states one by one, directly summing weights over all 256 states without reusing vectorized marginals."""
    c = np.asarray(condition, dtype=np.float64).reshape(1, -1)
    a, b = model.effective_fields(c)
    a, b = a[0], b[0]
    hidden = _hidden_table()
    weights = np.empty(N_HIDDEN_STATES)
    word_bits = np.empty((4, 128, 7))
    for g in range(128):
        word_bits[:, g, :] = ((g >> np.arange(7)) & 1)[None, :]
    out = np.zeros((4, 128))
    for k in range(N_HIDDEN_STATES):
        logits = a[:, None] + model.quadratic_coef @ hidden[k][:, None]  # [28,1]
        logw = float(b @ hidden[k] + _softplus(logits).sum())
        weights[k] = np.exp(logw)
        p1 = _sigmoid(logits)[:, 0]
        for h in range(4):
            bits = word_bits[h]
            logp_word = (bits * np.log(np.clip(p1[h * 7:(h + 1) * 7], 1e-300, None))).sum(axis=1) + \
                        ((1.0 - bits) * np.log(np.clip(1.0 - p1[h * 7:(h + 1) * 7], 1e-300, None))).sum(axis=1)
            out[h] += weights[k] * np.exp(logp_word)
    out /= weights.sum()
    return out


class CRBMTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261211)
        self.dim = 3
        self.model = CRBM(
            quadratic_coef=rng.normal(0.0, 0.08, size=(28, 8)),
            visible_bias=rng.normal(0.0, 0.05, size=28),
            hidden_bias=rng.normal(0.0, 0.05, size=8),
            visible_condition_coef=rng.normal(0.0, 0.03, size=(28, self.dim)),
            hidden_condition_coef=rng.normal(0.0, 0.03, size=(8, self.dim)),
        )
        self.condition = rng.normal(size=(1, self.dim))

    def test_exact_marginal_matches_bruteforce(self):
        fast = self.model.exact_marginal_gray(self.condition)[0]
        slow = brute_force_marginal(self.model, self.condition)
        self.assertLess(float(np.max(np.abs(fast - slow))), 1e-10)
        self.assertTrue(np.allclose(fast.sum(axis=1), 1.0, atol=1e-12))

    def test_exact_marginal_gray_physical_permutation(self):
        gray = self.model.exact_marginal_gray(self.condition)[0]
        physical = np.empty_like(gray)
        for h in range(4):
            for g in range(128):
                physical[h, int(gray_to_physical(np.asarray([g]))[0])] = gray[h, g]
        self.assertTrue(np.allclose(physical.sum(axis=1), 1.0))

    def test_exact_nll_matches_hidden_enumeration(self):
        rng = np.random.default_rng(4)
        visible = rng.integers(0, 2, size=(5, 28)).astype(np.float64)
        c = np.repeat(self.condition, 5, axis=0)
        nll = self.model.exact_nll(visible, c)
        # Compute log p(v|c) = logsumexp_h(-E(v,h)) - logZ directly over all 256 hidden states.
        logw, _ = self.model.exact_hidden_log_weights(c)
        logz = np.logaddexp.reduce(logw, axis=1)
        a, b = self.model.effective_fields(c)
        logpv = np.empty(5)
        for i in range(5):
            v = visible[i]
            energies = []
            for k in range(N_HIDDEN_STATES):
                h = _hidden_table()[k]
                e = -(v @ a[i] + h @ b[i] + np.sum((v @ self.model.quadratic_coef) * h))
                energies.append(-e)
            logpv[i] = np.logaddexp.reduce(np.asarray(energies)) - logz[i]
        self.assertLess(float(np.max(np.abs(nll + logpv))), 1e-10)

    def test_gibbs_stationary_marginal_close_to_exact(self):
        cfg_rng = np.random.default_rng(99)
        chains = (cfg_rng.random((64, 28)) < 0.5).astype(np.float64)
        c = self.condition
        collected = [[], [], [], []]
        for step in range(1200):
            chains, _ = self.model.gibbs_step(chains, c, cfg_rng)
            if step >= 400 and (step - 400) % 4 == 0:
                words = np.zeros((chains.shape[0], 4), dtype=np.int64)
                bits = chains.reshape(64, 4, 7)
                for h in range(4):
                    words[:, h] = (bits[:, h, :] * (1 << np.arange(7))).sum(axis=1)
                for h in range(4):
                    collected[h].append(words[:, h])
        exact = self.model.exact_marginal_gray(c)[0]
        tol = 0.035
        for h in range(4):
            values = np.concatenate(collected[h])
            freq = np.bincount(values, minlength=128) / values.size
            self.assertLess(float(np.max(np.abs(freq - exact[h]))), tol, msg=f"horizon {h}")


if __name__ == "__main__":
    unittest.main()
