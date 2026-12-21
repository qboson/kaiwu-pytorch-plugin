"""Interface closure regressions: budget contracts, CLI factory, full plans, and marginal PMF.

The tests do not call any real SDK. Ledger tests use temporary directories and small synthetic budgets; PMF tests use the distributed authoritative DDA-H codec.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from gpu_forecasting.cli import _load_sa_ledger
from gpu_forecasting.encoding import DDAHCodec, codes_to_gray_bits
from gpu_forecasting.forecasting import (
    bits_to_pmf_by_horizon,
    values_to_pmf_by_horizon,
)
from gpu_forecasting.sa_budget import (
    BudgetConfigError,
    load_budget_config,
)
from gpu_forecasting.sa_ledger import (
    BudgetExceeded,
    LedgerError,
    SALedger,
)

PKG = Path(__file__).resolve().parents[1]
CONFIG_DIR = PKG / "configs" / "sa_budgets"
CODEC_PATH = PKG / "assets" / "codecs" / "A100" / "DDA_H_V1.npz"


def _copy_config(name: str, tmp: Path, mutate=None) -> Path:
    data = json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))
    if mutate is not None:
        mutate(data)
    dst = tmp / name
    dst.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return dst


def _ns(**kwargs) -> argparse.Namespace:
    base = {"sa_ledger": None, "sa_budget_config": None, "sa_budget_category": "training"}
    base.update(kwargs)
    return argparse.Namespace(**base)


def _write_custom_config(tmp: Path, payload: dict) -> Path:
    dst = tmp / "custom_budget.json"
    dst.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return dst


class BudgetInterfaceTest(unittest.TestCase):
    def test_default_budget_still_enforced(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = _load_sa_ledger(_ns(sa_ledger=td))
            self.assertEqual(ledger.categories["prediction"], 2560)
            self.assertEqual(ledger.categories["training"], 384)
            ledger.begin_run(run_id="D-PRED", category="prediction", planned_calls=2560)
            self.assertEqual(ledger.begin_run(
                run_id="D-PRED", category="prediction", planned_calls=2560
            )["created"], False)
            with self.assertRaises(BudgetExceeded):
                ledger.begin_run(run_id="D-FULL", category="training", planned_calls=30400)
            with self.assertRaises(BudgetExceeded):
                ledger.begin_run(run_id="D-PRED2", category="prediction", planned_calls=2561)

    def test_cli_budget_factory_full_plans(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_train = _copy_config("single_gpu_full_training.json", Path(td))
            ledger = _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l_train"),
                                         sa_budget_config=str(cfg_train)))
            self.assertEqual(ledger.categories["training"], 30400)
            self.assertIsNotNone(ledger.budget_config_sha256)
            run = ledger.begin_run(run_id="FULL-T", category="training",
                                   planned_calls=30400)
            self.assertTrue(run["created"])

        with tempfile.TemporaryDirectory() as td:
            cfg_val = _copy_config("single_gpu_validation_658.json", Path(td))
            ledger = _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l_val"),
                                         sa_budget_config=str(cfg_val)))
            self.assertEqual(ledger.categories["prediction"], 42112)
            self.assertTrue(ledger.begin_run(
                run_id="FULL-V", category="prediction", planned_calls=42112)["created"])

        with tempfile.TemporaryDirectory() as td:
            cfg_test = _copy_config("single_gpu_historical_test_660.json", Path(td))
            ledger = _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l_test"),
                                         sa_budget_config=str(cfg_test)))
            self.assertEqual(ledger.categories["prediction"], 42240)
            self.assertTrue(ledger.begin_run(
                run_id="FULL-X", category="prediction", planned_calls=42240)["created"])

        with tempfile.TemporaryDirectory() as td:
            cfg_six = _copy_config("six_gpu_full_reproduction.json", Path(td))
            ledger = _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l_six"),
                                         sa_budget_config=str(cfg_six)))
            self.assertEqual(ledger.categories["training"], 182400)
            self.assertEqual(ledger.categories["prediction"], 506112)
            ledger.begin_run(run_id="SIX-TRAIN", category="training",
                             planned_calls=182400)
            ledger.begin_run(run_id="SIX-PRED", category="prediction",
                             planned_calls=506112)

    def test_oversized_plan_and_bad_config_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _copy_config("single_gpu_full_training.json", Path(td))
            ledger = _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l"),
                                         sa_budget_config=str(cfg)))
            with self.assertRaises(BudgetExceeded):
                ledger.begin_run(run_id="TOO-BIG", category="training",
                                 planned_calls=30401)
        with tempfile.TemporaryDirectory() as td:
            bad = _write_custom_config(Path(td), {
                "schema": "GPU_FORECASTING_SA_BUDGET_CONFIG_V1",
                "contract_id": "BAD",
                "description": "bad",
                "category_caps": {"prediction": 5, "training": 5,
                                  "research_comparison": 0, "diagnostic_recovery": 0},
                "primary_cap": 10, "hard_cap": 5,
            })
            with self.assertRaises(BudgetConfigError):
                load_budget_config(bad)

    def test_partially_used_budget_rejects_new_plan_at_begin(self):
        with tempfile.TemporaryDirectory() as td:
            payload = {
                "schema": "GPU_FORECASTING_SA_BUDGET_CONFIG_V1",
                "contract_id": "PARTIAL-PREFLIGHT",
                "description": "remaining-budget preflight",
                "category_caps": {"prediction": 4, "training": 2,
                                  "research_comparison": 0, "diagnostic_recovery": 1},
                "primary_cap": 5, "hard_cap": 7,
            }
            cfg = _write_custom_config(Path(td), payload)
            ledger = _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l"),
                                         sa_budget_config=str(cfg)))
            ledger.begin_run(run_id="R1", category="prediction", planned_calls=2)
            for _ in range(2):
                ledger.reserve(category="prediction", run_id="R1")
            # Category has 2 remaining, hard cap has 4 remaining; plan 3 must be rejected at begin_run.
            with self.assertRaises(BudgetExceeded) as ctx:
                ledger.begin_run(run_id="R2", category="prediction", planned_calls=3)
            self.assertIn("remaining budget", str(ctx.exception))
            # Plan 2 is accepted, but then only two executions are allowed.
            ledger.begin_run(run_id="R2B", category="prediction", planned_calls=2)
            for _ in range(2):
                ledger.reserve(category="prediction", run_id="R2B")
            with self.assertRaises(BudgetExceeded):
                ledger.begin_run(run_id="R3", category="prediction", planned_calls=1)

    def test_contract_registry_blocks_new_ledger_evasion(self):
        with tempfile.TemporaryDirectory() as td:
            payload = {
                "schema": "GPU_FORECASTING_SA_BUDGET_CONFIG_V1",
                "contract_id": "SMALL-CONTRACT",
                "description": "small split test",
                "category_caps": {"prediction": 2, "training": 1,
                                  "research_comparison": 0, "diagnostic_recovery": 1},
                "primary_cap": 3, "hard_cap": 4,
                "contract": {"cap": 4, "registry_path": "SA_BUDGET_REGISTRY.json"},
            }
            cfg = _write_custom_config(Path(td), payload)
            l1 = _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l1"),
                                     sa_budget_config=str(cfg)))
            l1.begin_run(run_id="L1", category="prediction", planned_calls=2)
            for _ in range(2):
                l1.reserve(category="prediction", run_id="L1")
            l2 = _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l2"),
                                     sa_budget_config=str(cfg)))
            l2.begin_run(run_id="L2", category="prediction", planned_calls=2)
            for _ in range(2):
                l2.reserve(category="prediction", run_id="L2")
            with self.assertRaises(BudgetExceeded):
                l2.begin_run(run_id="L3", category="prediction", planned_calls=1)
            self.assertEqual(l1.summary()["contract"]["total_attempts"], 4)
            self.assertEqual(l1.summary()["contract"]["n_ledgers"], 2)

    def test_budget_identity_blocks_silent_change(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _copy_config("single_gpu_full_training.json", Path(td))
            ledger = _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l"),
                                         sa_budget_config=str(cfg)))
            ledger.begin_run(run_id="R", category="training", planned_calls=30400)
            again = _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l"),
                                        sa_budget_config=str(cfg)))
            self.assertEqual(again.categories["training"], 30400)
            def mutate(d):
                d["category_caps"]["training"] = 30500
                d["primary_cap"] = 30500
                d["hard_cap"] = 30756
                d["contract"]["cap"] = 30756

            changed = _copy_config(
                "single_gpu_full_training.json", Path(td), mutate=mutate
            )
            with self.assertRaises(LedgerError):
                _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l"),
                                    sa_budget_config=str(changed)))
            # A new ledger also cannot use another budget digest under the same contract.
            with self.assertRaises(LedgerError):
                _load_sa_ledger(_ns(sa_ledger=str(Path(td) / "l_new"),
                                    sa_budget_config=str(changed)))

    def test_cli_parsers_and_open_errors(self):
        from gpu_forecasting.cli import build_parser

        parser = build_parser()
        for argv in (
            ["train", "--sa-budget-config", "budget.json", "--sa-ledger", "l"],
            ["predict", "--sa-budget-config", "budget.json", "--sa-ledger", "l"],
            ["full-train", "--sa-budget-config", "budget.json", "--sa-ledger", "l"],
            ["reproduce", "--sa-budget-config", "budget.json", "--sa-ledger", "l"],
        ):
            ns = parser.parse_args(argv)
            self.assertEqual(ns.sa_budget_config, "budget.json")
            self.assertEqual(ns.sa_ledger, "l")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(BudgetConfigError):
                _load_sa_ledger(_ns(
                    sa_ledger=str(Path(td) / "l"),
                    sa_budget_config=str(Path(td) / "missing.json"),
                ))

    def test_full_train_entry_passes_full_budget_to_begin_run(self):
        from gpu_forecasting import full_training as ft

        captured = {}

        class StopAfterBegin:
            def begin_run(self, **kwargs):
                captured.update(kwargs)
                raise RuntimeError("STOP_AFTER_BEGIN_RUN")

        fake_torch = mock.Mock()
        fake_torch.__version__ = "2.7.0+cpu"
        fake_torch.set_num_threads = mock.Mock()
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(ft, "_torch", return_value=fake_torch), \
                mock.patch.object(ft, "load_assembly", return_value={}), \
                mock.patch.object(ft, "resolve_research_root", return_value=Path(td)), \
                mock.patch.object(ft, "load_training_bundle", return_value=object()), \
                mock.patch.object(ft, "_base_identity", return_value={"stub": True}), \
                mock.patch.object(ft, "load_protocol",
                                  return_value={"protocol_sha256": "0" * 64}), \
                mock.patch.object(ft, "_training_request_identity",
                                  return_value={"stub": True}), \
                mock.patch.object(ft, "_check_existing_manifest", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                ft.run_full_training(
                    gpu="A100-P00", strategy="sa", seed=42, output_dir=td,
                    execute=True, confirm_token=ft.FULL_RUN_TOKEN,
                    i_understand_full_cost=True, sa_provider="real_sdk",
                    allow_real_sdk=True, sa_ledger=StopAfterBegin(),
                    sa_budget_category="training",
                )
            self.assertIn("STOP_AFTER_BEGIN_RUN", str(ctx.exception))
        self.assertEqual(captured["planned_calls"], 30400)
        self.assertEqual(captured["category"], "training")
        self.assertIn("GDF_", captured["run_id"])


@unittest.skipUnless(CODEC_PATH.is_file(), "A100 codec asset unavailable")
class SolverPluginLedgerGateTest(unittest.TestCase):
    def test_external_plugin_requires_persistent_ledger(self):
        from gpu_forecasting.cli import _sa_solver
        from gpu_forecasting.config import load_config
        from gpu_forecasting.samplers.kaiwu_sa import SAUnavailableError

        mod = types.ModuleType("test_solver_plugin_ledger")
        mod.solve = lambda J, *, seed, call_index: None
        sys.modules[mod.__name__] = mod
        old = os.environ.get("GPU_FORECASTING_SA_SOLVER")
        os.environ["GPU_FORECASTING_SA_SOLVER"] = mod.__name__
        try:
            with self.assertRaisesRegex(SAUnavailableError, "ledger"):
                _sa_solver(load_config()["sa"], allow_sdk=True, purpose="inference")
        finally:
            os.environ.pop("GPU_FORECASTING_SA_SOLVER", None)
            if old is not None:
                os.environ["GPU_FORECASTING_SA_SOLVER"] = old
            sys.modules.pop(mod.__name__, None)



class ForecastConfigValidationTest(unittest.TestCase):
    def test_gibbs_total_samples_must_match_config(self):
        from gpu_forecasting.forecasting import ForecastError, PredictionConfig
        from gpu_forecasting.samplers.gibbs import GibbsInferenceConfig

        cfg = PredictionConfig(
            backend="gibbs", n_samples=2048,
            gibbs=GibbsInferenceConfig(n_chains=32, n_samples=32),
        )
        with self.assertRaisesRegex(ForecastError, "n_chains"):
            cfg.validate()


@unittest.skipUnless(CODEC_PATH.is_file(), "A100 codec asset unavailable")
class HorizonPmfRegressionTest(unittest.TestCase):
    def test_bits_pmf_matches_full_decode(self):
        codec = DDAHCodec.load_npz(CODEC_PATH)
        # Cover duplicate atoms, zero state, and boundary states for each Horizon.
        codes = np.array([
            [0, 1, 127, 64],
            [0, 5, 127, 64],
            [5, 5, 64, 64],
            [64, 64, 64, 64],
            [127, 127, 127, 127],
            [0, 0, 0, 0],
        ], dtype=np.int64)
        bits = codes_to_gray_bits(codes)
        anchor = 2939.7700303827974
        values = codec.decode_demand(codes, anchor)
        expected = values_to_pmf_by_horizon(values, codec=codec, anchor=anchor)
        got = bits_to_pmf_by_horizon(bits, codec=codec, anchor=anchor)
        self.assertEqual(len(got), 4)
        for h, ((a1, p1), (a2, p2)) in enumerate(zip(got, expected)):
            self.assertEqual(a1.shape, a2.shape, h)
            self.assertTrue(np.all(np.asarray(a1) >= 0.0), h)
            self.assertTrue(np.allclose(np.asarray(a1), np.asarray(a2), rtol=0, atol=0), h)
            self.assertTrue(np.allclose(np.asarray(p1), np.asarray(p2), rtol=0, atol=0), h)
            self.assertAlmostEqual(float(np.sum(p1)), 1.0, places=12, msg=f"h={h}")
            self.assertEqual(len(a1), len(np.unique(a1)))
            self.assertTrue(np.all(np.asarray(p1) > 0.0))

    def test_bits_shape_guard_and_codec_requires_four(self):
        codec = DDAHCodec.load_npz(CODEC_PATH)
        with self.assertRaises(Exception):
            bits_to_pmf_by_horizon(np.zeros((3, 27), dtype=np.float64),
                                   codec=codec, anchor=0.0)
        # The decoder only accepts [N,4]; regression ensures the implementation does not pass [N,1] per Horizon.
        with self.assertRaises(Exception):
            codec.decode_demand(np.zeros((3, 1), dtype=np.int64), 0.0)


if __name__ == "__main__":
    unittest.main()
