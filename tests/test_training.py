"""End-to-end 1-step training smoke test for FrothLite v2."""

import unittest
import torch
from frothlite.model import FrothLite
from frothlite.train import ModelEMA, train_one_step


class TestTraining(unittest.TestCase):
    def test_one_step_cpu(self):
        model = FrothLite(base=16, up_mode="nearest")
        ema = ModelEMA(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.rand(2, 3, 64, 64)
        y = (torch.rand(2, 1, 64, 64) > 0.85).float()
        v = torch.ones_like(y)
        out = train_one_step(model, opt, x, y, v, [0, 1], seed=42, epoch=1, sweep=0, w_prob=0.1)
        ema.update(model)
        self.assertTrue(out["loss"] > 0.0)
        self.assertEqual(ema.updates, 1)


if __name__ == "__main__":
    unittest.main()
