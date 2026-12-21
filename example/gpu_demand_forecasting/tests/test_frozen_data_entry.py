"""Frozen research data entry regression tests.

Covers:
* float32-standardized last-frame inverse semantics for Train/Validation anchors;
* Test anchors use the raw demand series;
* The GPU1 codebook's ``train_bits`` are actually physical BINARY codes, so the training entry must remap them to Gray;
* Six-GPU Train/Validation/Test frozen read-only inputs: 26148 condition vectors and 72960 training horizon codes match anchors/bitstrings value by value (only run when read-only inputs are explicitly provided).
"""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

from gpu_forecasting import data
from gpu_forecasting.encoding import codes_to_gray_bits, construct_ddah
from gpu_forecasting.full_training import _bits_from_codec

ROOT = Path(__file__).resolve().parents[1]
_D1_ENV = os.environ.get("GPU_FORECASTING_D1_A0_INPUTS")
D1_INPUTS = Path(_D1_ENV) if _D1_ENV else None
GPU1_ASSEMBLY = os.environ.get("GPU_FORECASTING_GPU1_ASSEMBLY")
D1_AVAILABLE = bool(D1_INPUTS and D1_INPUTS.is_dir())


class FrozenAnchorSemanticsTest(unittest.TestCase):
    def test_validation_requires_train_preprocessor(self):
        rng = np.random.default_rng(7)
        n = max(data.TEST_ORIGINS) + data.HORIZONS + 1
        y = rng.random((n, data.G)) * 100.0
        sg = rng.random((n, data.G))
        sc = rng.random((n, data.G))
        active = rng.random((n, data.G))
        cal = rng.random((n, 5))
        with self.assertRaises(data.DataError):
            data.build_frozen_conditions(
                "A800-P00", "validation", target_curve=y,
                submitted_gcu=sg, submitted_count=sc, active_gcu=active,
                calendar=cal, preprocessor=None,
            )

    def test_train_anchor_uses_float32_inverse_not_raw_curve(self):
        rng = np.random.default_rng(20261213)
        n = max(data.TEST_ORIGINS) + data.HORIZONS + 1
        y = rng.random((n, data.G)) * 100.0 + 10.0
        sg = rng.random((n, data.G)) * 10.0
        sc = rng.random((n, data.G)) * 5.0
        active = rng.random((n, data.G))
        cal = rng.random((n, 5))
        prep = data.fit_frozen_condition_preprocessor(
            "A100-P00", target_curve=y, submitted_gcu=sg,
            submitted_count=sc, active_gcu=active, calendar=cal,
        )
        codec = construct_ddah(rng.normal(0.0, 100.0, size=(200, 4)))
        bundle = data.build_frozen_origin_bundle(
            "A100-P00", "train", target_curve=y, submitted_gcu=sg,
            submitted_count=sc, active_gcu=active, calendar=cal,
            codec=codec, preprocessor=prep, verify_train_bits=False,
        )
        direct = data.build_origin_bundle(
            "A100-P00", bundle.origins, bundle.conditions, y, codec=codec,
        )
        self.assertGreater(int(np.sum(direct.anchors != bundle.anchors)), 0)
        self.assertTrue(np.all(bundle.anchors >= 0.0))
        self.assertEqual(
            bundle.identity["anchor_rule"],
            "LAST_FRAME_FLOAT32_STD_DEMAND_INVERSE",
        )
        # On the same condition vector, reconstructed anchors match the float32 last-frame inverse formula.
        w = data.frozen_window("A100-P00")
        pos = 6 * w - 6 + data.GPU_ORDER.index("A100-P00")
        z = (
            bundle.conditions[:, 12 * w + pos].astype(np.float64)
            * prep.target_stds[pos] + prep.target_means[pos]
        )
        np.testing.assert_array_equal(bundle.anchors, np.maximum(0.0, np.expm1(z)))

    def test_test_anchor_uses_original_curve(self):
        rng = np.random.default_rng(3)
        n = max(data.TEST_ORIGINS) + data.HORIZONS + 1
        y = rng.random((n, data.G)) * 100.0
        sg = rng.random((n, data.G))
        sc = rng.random((n, data.G))
        active = rng.random((n, data.G))
        cal = rng.random((n, 5))
        prep = data.fit_frozen_condition_preprocessor(
            "H800-P00", target_curve=y, submitted_gcu=sg,
            submitted_count=sc, active_gcu=active, calendar=cal,
        )
        codec = construct_ddah(rng.normal(0.0, 100.0, size=(200, 4)))
        bundle = data.build_frozen_origin_bundle(
            "H800-P00", "test", target_curve=y, submitted_gcu=sg,
            submitted_count=sc, active_gcu=active, calendar=cal,
            codec=codec, preprocessor=prep, verify_train_bits=False,
        )
        g = data.GPU_ORDER.index("H800-P00")
        np.testing.assert_array_equal(bundle.anchors, y[bundle.origins, g])
        self.assertEqual(
            bundle.identity["anchor_rule"], "ORIGINAL_TARGET_DEMAND"
        )


class Gpu1CodecBitsTest(unittest.TestCase):
    def test_packaged_gpu1_train_bits_is_binary_not_gray(self):
        path = ROOT / "assets" / "codecs" / "GPU1" / "DDA_H_V1.npz"
        if not path.is_file():
            self.skipTest("GPU1 codebook asset not included in package")
        semantics = data.frozen_train_bits_semantics("GPU1-P00")
        self.assertEqual(semantics["key"], "train_bits")
        self.assertEqual(semantics["semantics"], "BINARY")
        bits, centres = _bits_from_codec(path)
        self.assertEqual(bits.shape, (data.TRAIN_ORIGINS.__len__(), 28))
        self.assertEqual(centres.shape, (4, 128))
        with np.load(path, allow_pickle=False) as z:
            raw = np.asarray(z["train_bits"], dtype=np.float32)
            codes = np.asarray(z["train_codes"], dtype=np.int64)
        expected_gray = codes_to_gray_bits(codes)
        np.testing.assert_array_equal(bits, expected_gray)
        # The packaged train_bits are BINARY; they must not be used directly as Gray.
        self.assertFalse(np.array_equal(bits, raw))
        shifts = np.arange(7, dtype=np.int64)
        binary = ((codes[..., None] >> shifts) & 1).astype(np.float32).reshape(
            codes.shape[0], 28
        )
        np.testing.assert_array_equal(raw, binary)

    @unittest.skipUnless(GPU1_ASSEMBLY, "authoritative GPU1 assembly NPZ not provided")
    def test_matches_gpu1_assembly_gray_bits(self):
        path = ROOT / "assets" / "codecs" / "GPU1" / "DDA_H_V1.npz"
        bits, _ = _bits_from_codec(path)
        with np.load(Path(GPU1_ASSEMBLY), allow_pickle=False) as z:
            authoritative = np.asarray(z["train_bits"], dtype=np.float32)
            self.assertEqual(
                str(np.asarray(z["encoding"]).item()),
                "REFLECTED_GRAY_LITTLE_ENDIAN",
            )
        np.testing.assert_array_equal(bits, authoritative)


@unittest.skipUnless(D1_AVAILABLE, "D1-A0 read-only inputs not provided")
class D1A0FrozenInputsRegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(D1_INPUTS / "hourly.npz", allow_pickle=False) as z:
            cls.hourly = {
                key: np.asarray(z[key]) for key in
                ("Y", "sg", "sc", "active", "calendar")
            }

    def _bundle(self, gpu, split, prep=None, verify=False):
        return data.build_frozen_origin_bundle(
            gpu, split, target_curve=self.hourly["Y"],
            submitted_gcu=self.hourly["sg"],
            submitted_count=self.hourly["sc"],
            active_gcu=self.hourly["active"],
            calendar=self.hourly["calendar"],
            preprocessor=prep, verify_train_bits=verify,
        )

    def test_six_gpu_three_splits_full_regression(self):
        total = 0
        training_hours = 0
        for gpu in data.GPU_ORDER:
            prep = data.fit_frozen_condition_preprocessor(
                gpu, target_curve=self.hourly["Y"],
                submitted_gcu=self.hourly["sg"],
                submitted_count=self.hourly["sc"],
                active_gcu=self.hourly["active"],
                calendar=self.hourly["calendar"],
            )
            for split, name in (("train", "train"), ("validation", "dev"),
                                ("test", "test")):
                frozen = np.load(D1_INPUTS / f"{gpu}_{name}.npz",
                                 allow_pickle=False)
                bundle = self._bundle(gpu, split, prep, verify=True)
                with self.subTest(gpu=gpu, split=split):
                    np.testing.assert_array_equal(bundle.origins, frozen["origins"])
                    np.testing.assert_array_equal(
                        bundle.conditions, frozen["conditions"]
                    )
                    np.testing.assert_array_equal(bundle.anchors, frozen["anchors"])
                    np.testing.assert_array_equal(bundle.targets, frozen["targets"])
                    np.testing.assert_array_equal(bundle.bits, frozen["bits"])
                    if split == "train":
                        self.assertTrue(
                            bundle.identity["train_bits_verified"]
                        )
                        self.assertEqual(
                            bundle.identity["train_bits_semantics"], "BINARY"
                            if gpu == "GPU1-P00" else "GRAY"
                        )
                total += int(bundle.origins.size)
                if split == "train":
                    training_hours += int(bundle.origins.size) * data.HORIZONS
        self.assertEqual(total, 26148)
        self.assertEqual(training_hours, 72960)

    def test_gpu1_bundle_bits_are_gray(self):
        bundle = self._bundle("GPU1-P00", "train", verify=True)
        with np.load(
            ROOT / "assets" / "codecs" / "GPU1" / "DDA_H_V1.npz",
            allow_pickle=False,
        ) as z:
            expected = codes_to_gray_bits(np.asarray(z["train_codes"]))
            np.testing.assert_array_equal(bundle.bits, expected)
            self.assertFalse(
                np.array_equal(bundle.bits, np.asarray(z["train_bits"], dtype=np.float32))
            )


if __name__ == "__main__":
    unittest.main()
