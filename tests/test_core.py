from __future__ import annotations

import unittest

import numpy as np
import torch

from utils.image_preprocess import normalize_to_01, soft_lowpass
from utils.sspf import soft_radial_noise_weight, soft_radial_phase_fusion


class ImagePreprocessTests(unittest.TestCase):
    def test_normalize_constant_array(self) -> None:
        result = normalize_to_01(np.ones((8, 8), dtype=np.float32))
        np.testing.assert_array_equal(result, np.zeros((8, 8), dtype=np.float32))

    def test_soft_lowpass_preserves_shape_and_finite_values(self) -> None:
        values = np.random.default_rng(0).normal(size=(16, 20)).astype(np.float32)
        result = soft_lowpass(values, ratio=0.2)
        self.assertEqual(result.shape, values.shape)
        self.assertTrue(np.isfinite(result).all())


class SoftPhaseFusionTests(unittest.TestCase):
    def test_zero_alpha_recovers_noise(self) -> None:
        generator = torch.Generator().manual_seed(0)
        noise = torch.randn((1, 4, 16, 16), generator=generator)
        reference = torch.randn((1, 4, 16, 16), generator=generator)
        fused = soft_radial_phase_fusion(noise, reference, alpha=0.0)
        torch.testing.assert_close(fused, noise, rtol=1e-4, atol=1e-5)

    def test_radial_weight_uses_reference_at_dc_and_noise_at_corner(self) -> None:
        weight = soft_radial_noise_weight(
            height=16,
            width=16,
            R=0.24,
            delta_R=0.02,
            gamma=1.0,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertEqual(tuple(weight.shape), (1, 1, 16, 16))
        self.assertEqual(float(weight[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(weight[0, 0, 8, 8]), 1.0)


if __name__ == "__main__":
    unittest.main()
