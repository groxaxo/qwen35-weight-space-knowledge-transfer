"""Recover independently constructed affine cross-width correspondences."""
import json
import unittest

import numpy as np

from aligned_key import fit_state_map, map_delta, map_state


class AlignedKeyTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(789)
        self.d_t, self.d_s, self.rank = 13, 9, 5
        self.Q_t = np.linalg.qr(self.rng.normal(size=(self.d_t, self.rank)))[0]
        self.Q_s = np.linalg.qr(self.rng.normal(size=(self.d_s, self.rank)))[0]
        self.R = np.linalg.qr(self.rng.normal(size=(self.rank, self.rank)))[0]
        self.mu_t = self.rng.normal(size=self.d_t) * 3
        self.mu_s = self.rng.normal(size=self.d_s) * 5
        self.scale = 2.7
        latent = self.rng.normal(size=(80, self.rank))
        latent -= latent.mean(axis=0)
        T = self.mu_t + latent @ self.Q_t.T
        S = self.mu_s + self.scale * latent @ self.R @ self.Q_s.T
        self.fit = fit_state_map(T, S, rank=self.rank)

    def test_recovers_rotation_scale_means_unequal_width_on_unseen_rows(self):
        latent = self.rng.normal(size=(17, self.rank))
        teacher = self.mu_t + latent @ self.Q_t.T
        truth = self.mu_s + self.scale * latent @ self.R @ self.Q_s.T
        np.testing.assert_allclose(map_state(teacher, self.fit), truth, atol=1e-11, rtol=1e-11)
        self.assertAlmostEqual(self.fit["scale"], self.scale, places=12)
        np.testing.assert_allclose(self.fit["mu_t"], self.mu_t, atol=1e-12)
        np.testing.assert_allclose(self.fit["mu_s"], self.mu_s, atol=1e-12)
        json.dumps(self.fit["metadata"], allow_nan=False)

    def test_delta_zero_and_affine_cancellation(self):
        zero = np.zeros(self.d_t)
        np.testing.assert_array_equal(map_delta(zero, self.fit), np.zeros(self.d_s))
        a, b = self.rng.normal(size=(2, self.d_t))
        np.testing.assert_allclose(map_state(a, self.fit) - map_state(b, self.fit),
                                   map_delta(a - b, self.fit), atol=1e-12)
        latent = self.rng.normal(size=self.rank)
        expected = self.scale * latent @ self.R @ self.Q_s.T
        np.testing.assert_allclose(map_delta(latent @ self.Q_t.T, self.fit), expected, atol=1e-11)

    def test_default_complement_is_mean_and_preservation_is_explicit(self):
        teacher = self.rng.normal(size=self.d_t)
        recipient = self.rng.normal(size=self.d_s)
        P = self.fit["P_s"]
        projection = np.eye(self.d_s) - P @ P.T
        mapped = map_state(teacher, self.fit)
        np.testing.assert_allclose((mapped - self.fit["mu_s"]) @ projection, 0, atol=1e-12)
        preserved = map_state(teacher, self.fit, preserve_outside=True, recipient_state=recipient)
        np.testing.assert_allclose((preserved - self.fit["mu_s"]) @ projection,
                                   (recipient - self.fit["mu_s"]) @ projection, atol=1e-12)
        np.testing.assert_allclose((preserved - mapped) @ P, 0, atol=1e-12)
        with self.assertRaises(ValueError):
            map_state(teacher, self.fit, preserve_outside=True)

    def test_rank_cap_and_bad_inputs(self):
        T = self.rng.normal(size=(6, 9))
        S = self.rng.normal(size=(6, 7))
        fit = fit_state_map(T, S, rank=256)
        self.assertEqual(fit["P_t"].shape, (9, 5))
        self.assertEqual(fit["P_s"].shape, (7, 5))
        with self.assertRaises(ValueError):
            fit_state_map(T, S[:-1])
        with self.assertRaises(ValueError):
            fit_state_map(np.ones_like(T), S)
        with self.assertRaises(ValueError):
            fit_state_map(T, S, rank=0)
        with self.assertRaises(ValueError):
            map_state(np.zeros(11), self.fit)


if __name__ == "__main__":
    unittest.main()
