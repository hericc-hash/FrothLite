"""Photometric regression checks against the original training and evaluation code."""

import unittest

import torch

from frothlite.photometric import CONDITIONS, online_photometric_jitter, optical_view


class OpticalTests(unittest.TestCase):
    def test_reference_views(self):
        # Per-view mean and standard deviation for a uniform gray reference frame.
        expected = {
            "clean": [(0.5, 0.0)],
            "global_dark_mod": [(0.3, 0.0)],
            "global_dark_sev": [(0.2, 0.0)],
            "global_bright_mod": [(0.625, 0.0)],
            "spatial_mod": [(0.562499174, 0.126720062), (0.448523166, 0.082843752)],
            "highlight_mod": [(0.502018247, 0.015302568), (0.501823994, 0.015406167)],
            "combined_unseen": [(0.502378267, 0.076297401), (0.509582038, 0.082354514)],
        }
        self.assertEqual(CONDITIONS, {name: len(reps) for name, reps in expected.items()})
        frame = torch.full((3, 64, 64), 0.5)
        state = torch.random.get_rng_state()
        for name, reps in expected.items():
            for rep, (mean, std) in enumerate(reps):
                with self.subTest(condition=name, rep=rep):
                    view = optical_view(frame, "sample", name, rep).double()
                    self.assertAlmostEqual(view.mean().item(), mean, delta=1e-6)
                    self.assertAlmostEqual(view.std().item(), std, delta=1e-6)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_reference_training_batch(self):
        # This seed exercises clean, gamma, spatial and glare branches twice each.
        batch = torch.full((8, 3, 64, 64), 0.5)
        valid = torch.ones((8, 1, 64, 64))
        valid[:, :, :4] = 0
        output, counts = online_photometric_jitter(batch, valid, "zinc", 42, 1, 0, range(8))
        self.assertEqual(
            counts,
            dict(photo_clean=2, global_gamma=2, spatial_illum=2, specular_glare=2),
        )
        means = torch.tensor(
            [0.468768237, 0.5, 0.501011959, 0.456147615, 0.500407649, 0.5, 0.529007473, 0.59480603],
            dtype=torch.float64,
        )
        torch.testing.assert_close(output.double().mean((1, 2, 3)), means, atol=1e-6, rtol=0)
