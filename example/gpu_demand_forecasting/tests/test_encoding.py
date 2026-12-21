"""Offline tests for DDA-H / Gray encoding and decoding."""
from __future__ import annotations

import unittest

import numpy as np

from gpu_forecasting.encoding import (
    DDAHCodec,
    bits_to_integers,
    codes_to_gray_bits,
    construct_ddah,
    gather_physical_from_gray_pmf,
    gray_bits_to_codes,
    gray_inverse_xor,
    integers_to_bits,
    physical_to_gray_table,
    verify_gray_mapping,
)


class EncodingTest(unittest.TestCase):
    def test_gray_mapping(self):
        checks = verify_gray_mapping()
        self.assertTrue(checks["all_pass"])
        self.assertEqual(checks["central_63_64_65"], [32, 96, 97])

    def test_gray_inverse(self):
        table = physical_to_gray_table()
        self.assertTrue(np.array_equal(gray_inverse_xor(table), np.arange(128)))

    def test_bit_roundtrip(self):
        rng = np.random.default_rng(7)
        codes = rng.integers(0, 128, size=(50, 4))
        bits = codes_to_gray_bits(codes)
        self.assertEqual(bits.shape, (50, 28))
        self.assertTrue(np.all((bits == 0) | (bits == 1)))
        recovered = gray_bits_to_codes(bits)
        self.assertTrue(np.array_equal(recovered, codes))
        values = rng.integers(0, 128, size=25)
        flat = integers_to_bits(values).reshape(1, -1)
        self.assertTrue(np.array_equal(bits_to_integers(flat)[0], values))

    def test_codec_roundtrip_and_physical_decode(self):
        rng = np.random.default_rng(11)
        codes = rng.integers(0, 128, size=(100, 4))
        centres = np.tile(np.arange(-64, 64, dtype=np.int64), (4, 1))
        codec = DDAHCodec.from_centres(centres)
        decoded = codec.decode_codes(codes)
        self.assertEqual(decoded.shape, (100, 4))
        demand = codec.decode_demand(codes, anchor=5.0)
        self.assertTrue(np.all(demand >= 0.0))
        self.assertTrue(np.array_equal(demand, np.maximum(0.0, 5.0 + decoded)))

    def test_construct_ddah_preserves_frozen_layout(self):
        rng = np.random.default_rng(20261211)
        residual = rng.normal(0.0, 60.0, size=(3000, 4))
        residual = np.vstack([residual, np.full((1, 4), -150.0), np.full((1, 4), 150.0)])
        codec = construct_ddah(residual)
        self.assertEqual(codec.centres.shape, (4, 128))
        for h in range(4):
            self.assertTrue(np.all(np.diff(codec.centres[h]) > 0))
            self.assertEqual(int(codec.centres[h, 63]), -1)
            self.assertEqual(int(codec.centres[h, 64]), 0)
            self.assertEqual(int(codec.centres[h, 65]), 1)
        payload = codec.to_dict()
        restored = DDAHCodec.from_dict(payload)
        self.assertTrue(np.array_equal(restored.centres, codec.centres))

    def test_gather_physical_pmf_preserves_mass(self):
        rng = np.random.default_rng(3)
        p = rng.random((2, 4, 128))
        p = p / p.sum(axis=-1, keepdims=True)
        physical = gather_physical_from_gray_pmf(p)
        self.assertEqual(physical.shape, p.shape)
        self.assertTrue(np.allclose(physical.sum(axis=-1), 1.0))
        self.assertTrue(np.allclose(np.sort(physical, axis=-1), np.sort(p, axis=-1)))


if __name__ == "__main__":
    unittest.main()
