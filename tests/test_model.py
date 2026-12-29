"""Unit tests for FrothLite v2 (HHLB-HW-C16) architecture and parameter count."""

import unittest
import torch
from frothlite.model import FrothLite, HHLB_HW


class TestModel(unittest.TestCase):
    def test_hhlb_hw_c16_exact_params_and_shape(self):
        m = FrothLite(base=16, up_mode="nearest")
        self.assertEqual(m.count_parameters(), 758529)
        x = torch.randn(2, 3, 384, 384)
        y = m(x)
        self.assertEqual(tuple(y.shape), (2, 1, 384, 384))

    def test_hhlb_c9_legacy_params(self):
        m = HHLB_HW(base=9, up_mode="bilinear")
        self.assertEqual(m.count_parameters(), 241516)


if __name__ == "__main__":
    unittest.main()
