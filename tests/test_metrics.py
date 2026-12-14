"""Small geometric and photometric fixtures for the evaluation protocol."""

import unittest

import numpy as np

from frothlite.metrics import distance_bins, metrics, topology, weak_scores


class BoundaryTests(unittest.TestCase):
    def test_empty_masks_and_tolerance(self):
        empty = np.zeros((12, 16), dtype=bool)
        line = empty.copy()
        line[4, 2:14] = True
        self.assertEqual(metrics(empty, empty)["dice"], 1.0)
        self.assertEqual(metrics(empty, line)["hd95"], 20.0)
        self.assertEqual(metrics(line, empty)["recall"], 0.0)
        shifted = metrics(np.roll(line, 2, axis=0), line)
        self.assertEqual(shifted["dice"], 0.0)
        self.assertEqual(shifted["bf1_at_1"], 0.0)
        self.assertEqual(shifted["bf1_at_2"], 1.0)
        self.assertEqual(shifted["hd95"], 2.0)

    def test_distance_intervals(self):
        truth = np.zeros((11, 11), dtype=bool)
        truth[5, 5] = True
        pred = truth.copy()
        pred[5, [6, 7, 8, 9, 10]] = True
        bins = distance_bins(pred, truth)
        self.assertEqual([bins[f"fp_distance_{key}"] for key in ("0_1", "1_2", "2_4", "gt4")],
                         [1, 1, 2, 1])
        self.assertEqual(sum(bins.values()), 5)

    def test_weak_boundary_ties_and_recall(self):
        rgb = np.zeros((9, 9, 3), dtype=np.uint8)
        rgb[:, 5:] = 255
        truth = np.zeros((9, 9), dtype=bool)
        truth[:, [2, 4]] = True
        pred = truth.copy()
        pred[:, 2] = False
        weak, strong = weak_scores(rgb, pred, truth)
        self.assertEqual(weak["n"], 9)
        self.assertEqual(weak["br_at_1"], 0.0)
        self.assertEqual(weak["br_at_2"], 1.0)
        self.assertEqual(strong["br_at_0"], 1.0)
        self.assertEqual(weak_scores(rgb, pred, np.zeros_like(truth)), [])


class TopologyTests(unittest.TestCase):
    def test_merge_and_split(self):
        blank = np.zeros((25, 25), dtype=bool)
        wall = blank.copy()
        wall[:, 12] = True
        merge = topology(blank, wall)
        self.assertAlmostEqual(merge["vi_merge"], 1.0)
        self.assertAlmostEqual(merge["vi_split"], 0.0)
        split = topology(wall, blank)
        self.assertAlmostEqual(split["vi_merge"], 0.0)
        self.assertAlmostEqual(split["vi_split"], 1.0)
        self.assertEqual(split["support_pixels"], 600)
        self.assertEqual(split["fixed_support_pixels"], 625)

    def test_broken_loop(self):
        ring = np.zeros((9, 9), dtype=bool)
        ring[2:7, 2:7] = True
        ring[3:6, 3:6] = False
        opened = ring.copy()
        opened[2, 4] = False
        scores = topology(opened, ring)
        self.assertEqual(scores["enclosed_ref"], 1)
        self.assertEqual(scores["enclosed_signed"], -1)
        self.assertEqual(scores["enclosed_abs"], 1)

    def test_fixed_support_respects_disconnected_domains(self):
        valid = np.ones((9, 9), dtype=bool)
        valid[:, 4] = False
        truth = np.zeros_like(valid)
        pred = truth.copy()
        pred[:, :4] = True
        scores = topology(pred, truth, valid)
        self.assertEqual(scores["coverage"], 0.5)
        self.assertEqual(scores["fixed_failed"], 1)
        self.assertIsNone(scores["fixed_vi_split"])
        self.assertEqual(scores["fixed_support_pixels"], 0)
