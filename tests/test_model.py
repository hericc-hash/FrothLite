"""Regression tests for the forward APIs, sampler portability and data convention."""

import tempfile
from pathlib import Path
import unittest
import zlib

import numpy as np
from PIL import Image
import torch

from frothlite.infer import load_model, read_mask, save_prediction
from frothlite.model import FrothLite
from frothlite.ridge import sampling_seed
from frothlite.train import learning_rate, read_split


class ModelTests(unittest.TestCase):
    def test_inference_and_relation_interfaces(self):
        model = load_model()
        self.assertEqual(sum(t.numel() for t in model.parameters()), 241684)
        x = torch.rand((2, 3, 65, 63), generator=torch.Generator().manual_seed(42))
        coords = torch.tensor([[0, 7, 17, 3], [1, 56, 12, 1], [0, 7, 17, 3]])
        with torch.inference_mode():
            logits, sampled, _ = model.forward_train(x, coords)
            diagnostic = model.diagnostic(x)
            torch.testing.assert_close(logits, model(x))
            torch.testing.assert_close(logits, diagnostic["base"] + diagnostic["delta"])
            raw = diagnostic["relation_logits"]
            b, row, col, d = coords.unbind(1)
            torch.testing.assert_close(sampled, raw[b, d, :, row, col])
            self.assertEqual(raw.shape, (2, 4, 3, 65, 63))
            self.assertTrue((diagnostic["delta"].abs() <= diagnostic["alpha"] + 1e-6).all())
            self.assertFalse(diagnostic["valid_directions"][0, :, 0, 0].any())
            self.assertTrue(diagnostic["valid_directions"][0, :, 4, 4].all())

    def test_gradient_on_empty_samples(self):
        model = FrothLite().train()
        logits, raw, _ = model.forward_train(torch.rand(2, 3, 32, 32),
                                             torch.empty(0, 4, dtype=torch.long))
        self.assertEqual(raw.shape, (0, 3))
        logits.mean().backward()
        self.assertTrue(torch.isfinite(model.rel_out.weight.grad).all())

    def test_mask_polarity_and_threshold(self):
        prob = np.zeros((384, 384), np.float32)
        prob[:, 0] = 0.5
        prob[:, 1] = 0.499
        prob[:, 2] = 1.0
        with tempfile.TemporaryDirectory() as folder:
            save_prediction(prob, folder, "check")
            path = Path(folder) / "check.boundary.png"
            with Image.open(path) as im:
                self.assertEqual(list(np.asarray(im)[0, :3]), [0, 255, 0])
            np.testing.assert_array_equal(read_mask(path), prob >= 0.5)

    def test_schedule_and_portable_sampler(self):
        self.assertAlmostEqual(learning_rate(1), 0.0004)
        self.assertAlmostEqual(learning_rate(5), 0.002)
        self.assertAlmostEqual(learning_rate(120), 0.00002)
        for name in ("example", "data/样本.jpg"):
            suffix = (name + "|sbsl").encode()
            metadata = len(suffix), zlib.crc32(suffix)
            self.assertEqual(sampling_seed(43, 17, name), sampling_seed(43, 17, metadata))

    def test_development_frames_excluded_from_training(self):
        with self.assertRaises(ValueError):
            read_split(Path("examples/dev/manifest.csv"), Path("examples/dev"))
