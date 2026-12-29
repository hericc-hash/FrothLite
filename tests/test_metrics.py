"""Unit tests for boundary, topology, and 4-CC flotation soft-sensing metrics."""

import unittest
import numpy as np
from frothlite.metrics import boundary_metrics, soft_sensing_metrics, soft_sensing_readout, topology_vi


class TestMetrics(unittest.TestCase):
    def test_perfect_closed_bubbles(self):
        mask = np.ones((64, 64), dtype=bool)
        mask[10:26, 10:26] = False  # 16x16 interior bubble (256 px^2)
        mask[32:48, 32:48] = False  # 16x16 interior bubble (256 px^2)
        bm = boundary_metrics(mask, mask)
        self.assertAlmostEqual(bm["dice"], 1.0)
        self.assertAlmostEqual(bm["bf1_at_2"], 1.0)
        tm = topology_vi(mask, mask)
        self.assertAlmostEqual(tm["vi_merge"], 0.0)
        ss = soft_sensing_readout(mask)
        self.assertEqual(ss["N_pred"], 2)
        sm = soft_sensing_metrics(mask, mask)
        self.assertAlmostEqual(sm["RE_N"], 0.0)
        self.assertAlmostEqual(sm["RE_d32"], 0.0)
        self.assertAlmostEqual(sm["BSD_W1"], 0.0)


if __name__ == "__main__":
    unittest.main()
