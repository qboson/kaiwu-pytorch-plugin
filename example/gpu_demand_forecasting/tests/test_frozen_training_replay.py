"""Source-anchored regression tests for frozen training replay (skipped when research assets are missing).

These tests bind the customer implementation to frozen research training:

* Gibbs CD-5: replay steps 1 and 10 starting from the STEP_0000 checkpoint, frozen torch RNG, frozen orders, frozen Gray training bits, and frozen conditions;
* SA Visible-RB: reconstruct analytic negative stats from the 32×32 visible samples recorded in frozen diagnostics and replay step 1;
* Both cases must be ``BYTE_EXACT`` field by field and must not issue any real SDK calls.
"""
from __future__ import annotations

import os
import unittest
from pathlib import Path

RESEARCH = Path(os.environ.get(
    "GPU_FORECASTING_RESEARCH_ROOT",
    "<RESEARCH_PHASE2>",
))
PHASE2 = RESEARCH / "phase2"
RUNS = PHASE2 / "c5_d_c" / "results" / "training" / "S42"
DERIVED = (
    PHASE2 / "p2_s0_r1_research_ready_baseline_v1_0" / "assets"
    / "p0_review_extracted"
    / "P2_CLIENT_P0_REAL_DATA_AND_SIX_CURVES_FASTTRACK_20261124"
    / "artifacts" / "derived" / "A100-P00"
)
B7 = PHASE2 / "p2_b7_a0_unified_dda_h_gray_cross_gpu_validation_v1_0"
CODEC = B7 / "codecs" / "A100" / "DDA_H_V1.npz"
ORDERS = B7 / "runs" / "A100_DDA_H_GRAY_W12_FULL_TRAIN_S42" / "orders.npz"

ASSETS_PRESENT = (
    (RUNS / "GIBBS_CD5" / "A100" / "checkpoints" / "STEP_0000.pt").is_file()
    and (RUNS / "SA256_N32_RB" / "A100" / "diagnostics" / "STEP_0001.npz").is_file()
    and (DERIVED / "train_conds.npy").is_file()
    and CODEC.is_file()
    and ORDERS.is_file()
)
try:
    import torch  # noqa: F401
    TORCH_PRESENT = True
except Exception:  # noqa: BLE001
    TORCH_PRESENT = False


@unittest.skipUnless(ASSETS_PRESENT and TORCH_PRESENT, "frozen training assets or torch unavailable")
class FrozenTrainingReplayTest(unittest.TestCase):
    def test_gibbs_cd5_replay_is_byte_exact(self):
        from gpu_forecasting.frozen_training import (
            BYTE_EXACT,
            replay_gibbs,
        )

        result = replay_gibbs(
            RUNS / "GIBBS_CD5" / "A100",
            DERIVED,
            max_steps=10,
            codec_path=CODEC,
            orders_path=ORDERS,
        )
        self.assertEqual(result["classification"], BYTE_EXACT)
        self.assertEqual(result["formal_training_updates"], 0)
        self.assertEqual(result["replay_updates"], 10)
        self.assertEqual(result["numerics"], "TORCH_FLOAT32_FROZEN_STATE_DICT_AND_RNG")
        identity = result["identity_checks"]
        for key in ("train_conds_file_sha256", "train_gray_bits_sha256", "orders_file_sha256"):
            self.assertEqual(identity[key]["status"], "MATCH")
        by_step = {s["step"]: s for s in result["steps"]}
        for step in (1, 10):
            self.assertEqual(by_step[step]["status"], BYTE_EXACT)
            self.assertTrue(by_step[step]["checks"])
            for check in by_step[step]["checks"]:
                self.assertEqual(check["status"], BYTE_EXACT, check)

    def test_sa_visible_rb_replay_is_byte_exact_without_sdk(self):
        from gpu_forecasting.frozen_training import (
            BYTE_EXACT,
            replay_sa,
        )

        result = replay_sa(
            RUNS / "SA256_N32_RB" / "A100",
            DERIVED,
            max_steps=10,
        )
        self.assertEqual(result["classification"], BYTE_EXACT)
        self.assertEqual(result["replay_updates"], 1)
        self.assertEqual(result["sdk_calls"], 0)
        self.assertEqual(result["formal_training_updates"], 0)
        self.assertEqual(result["real_sdk_status"], "PENDING_REAL_SDK")
        step = result["steps"][0]
        self.assertEqual(step["step"], 1)
        self.assertEqual(step["status"], BYTE_EXACT)
        for check in step["checks"]:
            self.assertEqual(check["status"], BYTE_EXACT, check)


class FrozenReplayGuardTest(unittest.TestCase):
    def test_formal_950_step_training_is_refused(self):
        from gpu_forecasting.frozen_training import (
            MAX_REPLAY_STEPS,
            FrozenReplayError,
            replay_gibbs,
        )

        with self.assertRaises(FrozenReplayError):
            replay_gibbs("run", "derived", max_steps=MAX_REPLAY_STEPS + 1,
                         codec_path="codec.npz", orders_path="orders.npz")


if __name__ == "__main__":
    unittest.main()
