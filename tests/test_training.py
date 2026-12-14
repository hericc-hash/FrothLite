"""Synthetic checks for the training-only parts of FrothLite."""

import unittest

import numpy as np
import torch

from frothlite.losses import relation_loss, total_loss
from frothlite.photometric import online_photometric_jitter
from frothlite.ridge import IGNORE, NEUTRAL, SAME, SEP, RidgeTargets, batch_sample


class RidgeTests(unittest.TestCase):
    def setUp(self):
        self.wall = np.zeros((33, 33), dtype=bool)
        self.valid = np.ones_like(self.wall)

    def test_clear_ignored_and_invalid(self):
        self.assertEqual(RidgeTargets(self.wall, self.valid).labels_at(16, 16), [SAME] * 4)
        self.wall[16, 20] = True  # Horizontal anchor on a boundary.
        self.assertEqual(RidgeTargets(self.wall, self.valid).labels_at(16, 16)[0], IGNORE)
        self.valid[8, 8] = False
        self.assertEqual(RidgeTargets(self.wall, self.valid).labels_at(16, 16), [IGNORE] * 4)

    def test_wall_thickness_and_third_region_guard(self):
        for radius in (1, 2, 3):
            self.wall.fill(False)
            self.wall[:, 17 - radius:17 + radius] = True
            targets = RidgeTargets(self.wall, self.valid)
            self.assertEqual(targets.radius[16, 16], radius)
            self.assertEqual(targets.labels_at(16, 16)[0], SEP)
            if radius > 1:
                # The next smaller deletion cannot bridge this wall.
                targets.radius[16, 16] -= 1
                self.assertEqual(targets.labels_at(16, 16)[0], NEUTRAL)
        self.wall.fill(False)
        self.wall[:, 15:19] = True
        self.wall[17, :15] = True  # A 5 x 5 deletion would merge three regions.
        self.assertEqual(RidgeTargets(self.wall, self.valid).labels_at(16, 16)[0], NEUTRAL)

    def test_center_pools_and_empty_batch(self):
        y = np.zeros((1, 1, 64, 64), dtype=bool)
        y[:, :, :, 32] = True
        valid = np.ones_like(y)
        rows = batch_sample(y, valid, ["sample"], seed=3, epoch=1)
        np.testing.assert_array_equal(rows, batch_sample(y, valid, ["sample"], 3, 1))
        centers = np.unique(rows[:, 1:3], axis=0)
        dist = np.abs(centers[:, 1] - 32)
        self.assertEqual((dist == 0).sum(), 32)
        self.assertEqual(((dist > 0) & (dist <= 4)).sum(), 32)
        self.assertEqual((dist > 4).sum(), 16)
        self.assertEqual(batch_sample(y, ~valid, ["sample"], 3, 1).shape, (0, 5))


class TrainingTests(unittest.TestCase):
    def test_jitter_is_repeatable_and_masked(self):
        image = torch.full((8, 3, 16, 16), 0.5)
        valid = torch.ones((8, 1, 16, 16))
        valid[:, :, :4] = 0
        args = (image, valid, "zinc", 3, 2, 1, range(8))
        state = torch.random.get_rng_state()
        output, counts = online_photometric_jitter(*args, prob=1.0)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(counts["photo_clean"], 0)
        self.assertTrue(torch.equal(output, online_photometric_jitter(*args, prob=1.0)[0]))
        self.assertTrue(torch.equal(output[:, :, :4], image[:, :, :4]))
        self.assertFalse(torch.equal(output, image))
        self.assertTrue(torch.equal(online_photometric_jitter(*args, prob=0.0)[0], image))

    def test_masked_dice_and_class_means(self):
        logits = torch.zeros(1, 1, 1, 2, requires_grad=True)
        target = torch.ones_like(logits)
        valid = torch.tensor([[[[1.0, 0.0]]]])
        rel = torch.tensor([[2., 0., 0.], [1., 0., 1.], [0., 0., 4.]], requires_grad=True)
        labels = torch.tensor([0, 0, 2])
        loss, seg, ce = total_loss(logits, target, valid, rel, labels)
        nll = -rel.log_softmax(1)
        torch.testing.assert_close(ce, (nll[:2, 0].mean() + 0.5 * nll[2, 2]) / 1.5)
        self.assertAlmostEqual(seg.item(), 1 - 1.001 / 1.501, places=6)
        torch.testing.assert_close(loss, seg + 0.2 * ce)
        loss.backward()
        self.assertEqual(logits.grad[0, 0, 0, 1].item(), 0)
        self.assertGreater(rel.grad.abs().sum().item(), 0)
        self.assertEqual(relation_loss(rel[:0], labels[:0]).item(), 0)
