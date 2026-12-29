"""Unit tests for 2-px boundary-band unidirectional consistency loss and warmup schedule."""

import unittest
import torch
from frothlite.losses import (
    DEFAULT_W_PROB_MAX,
    boundary_band_consistency_loss,
    boundary_band_mask,
    consistency_warmup_weight,
    soft_dice_loss,
)


class TestLosses(unittest.TestCase):
    def test_boundary_band_and_stop_gradient(self):
        y = torch.zeros(1, 1, 32, 32)
        y[:, :, 16, :] = 1.0
        v = torch.ones_like(y)
        band = boundary_band_mask(y, v, radius_px=2.0)
        # 5 rows (14..18) x 32 cols = 160 pixels
        self.assertEqual(int(band.sum().item()), 5 * 32)

        lc = torch.randn(1, 1, 32, 32, requires_grad=True)
        lp = torch.randn(1, 1, 32, 32, requires_grad=True)
        loss = boundary_band_consistency_loss(lc, lp, band)
        loss.backward()
        self.assertIsNone(lc.grad)  # strict unidirectional stop-gradient!
        self.assertIsNotNone(lp.grad)
        self.assertGreater(float(lp.grad.abs().sum().item()), 0.0)

    def test_warmup_schedule(self):
        self.assertAlmostEqual(consistency_warmup_weight(0), 0.0)
        self.assertAlmostEqual(consistency_warmup_weight(10), 0.5 * DEFAULT_W_PROB_MAX)
        self.assertAlmostEqual(consistency_warmup_weight(20), DEFAULT_W_PROB_MAX)
        self.assertAlmostEqual(consistency_warmup_weight(120), DEFAULT_W_PROB_MAX)

    def test_soft_dice_bounds(self):
        y = torch.zeros(1, 1, 16, 16)
        y[:, :, 8, :] = 1.0
        logits = torch.where(y > 0.5, torch.tensor(10.0), torch.tensor(-10.0))
        self.assertLess(float(soft_dice_loss(logits, y).item()), 0.01)


if __name__ == "__main__":
    unittest.main()
