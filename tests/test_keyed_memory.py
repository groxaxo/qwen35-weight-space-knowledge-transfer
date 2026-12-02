"""Independent full-MLP checks of the sparse keyed writer."""
import json
import unittest

import numpy as np

from keyed_memory import bf16_round, compile_keyed_memory


def full_mlp(X, G, U, W):
    # Deliberately independent from keyed_memory.silu/unit_activations.
    gate = np.asarray(X, np.float64) @ np.asarray(G, np.float64).T
    up = np.asarray(X, np.float64) @ np.asarray(U, np.float64).T
    return (gate / (1.0 + np.exp(-gate)) * up) @ np.asarray(W, np.float64).T


def fixture():
    rng = np.random.default_rng(491)
    d, m = 12, 8
    X = np.zeros((4, d), np.float32)
    X[0:2, 0] = 1
    X[2:4, 1] = 1
    X[:, 4] = [-0.1, 0.1, -0.1, 0.1]
    anchors = np.eye(d, dtype=np.float32)[2:]
    G = np.zeros((m, d), np.float32)
    G[0, 0] = 2
    G[1, 1] = 3
    G[2:, 2:] = 0.5
    U = G.copy()
    W = rng.normal(size=(d, m)).astype(np.float32)
    values = rng.normal(size=(2, d)).astype(np.float32)
    D = np.repeat(values, 2, axis=0)
    return X, D, ["f0", "f0", "f1", "f1"], anchors, G, U, W


def replace(G, U, W, artifact):
    G, U, W = G.copy(), U.copy(), W.copy()
    ix = artifact["units"]
    G[ix] = artifact["gate_rows"]
    U[ix] = artifact["up_rows"]
    W[:, ix] = artifact["down_columns"]
    return G, U, W


class KeyedMemoryTests(unittest.TestCase):
    def test_full_mlp_target_and_unseen_variants_with_locality(self):
        X, D, groups, N, G, U, W = fixture()
        a = compile_keyed_memory(X, D, groups, N, G, U, W,
                                 key_ridge=1e-8, value_ridge=1e-9)
        self.assertEqual(a["units"].tolist(), [0, 1])
        edited = replace(G, U, W, a)
        actual = full_mlp(X, *edited) - full_mlp(X, G, U, W)
        np.testing.assert_allclose(actual, D, atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(full_mlp(N, *edited), full_mlp(N, G, U, W), atol=1e-10)
        # A new nuisance coordinate and magnitude were never in edit rows.
        V = X.copy()
        V[:, 4] = 0
        V[:, 7] = [0.17, -0.19, 0.23, -0.29]
        np.testing.assert_allclose(full_mlp(V, *edited) - full_mlp(V, G, U, W), D,
                                   atol=3e-5, rtol=3e-5)
        self.assertGreater(a["metadata"]["removed_train_contribution_norm"], 10)
        json.dumps(a["metadata"], allow_nan=False)

    def test_zero_delta_preserves_nonzero_removed_contribution(self):
        X, D, groups, N, G, U, W = fixture()
        D[:] = 0
        a = compile_keyed_memory(X, D, groups, N, G, U, W,
                                 key_ridge=1e-8, value_ridge=1e-9)
        edited = replace(G, U, W, a)
        # Without old-unit compensation this loses a large base contribution.
        np.testing.assert_allclose(full_mlp(X, *edited), full_mlp(X, G, U, W),
                                   atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(full_mlp(N, *edited), full_mlp(N, G, U, W), atol=1e-10)

    def test_bf16_weight_features_and_values_survive_actual_torch_mlp(self):
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            self.skipTest("PyTorch unavailable; GPU runtime supplies the real BF16 check")
        X, D, groups, N, G, U, W = fixture()
        X, N, G, U, W = [bf16_round(t) for t in (X, N, G, U, W)]
        a = compile_keyed_memory(X, D, groups, N, G, U, W,
                                 key_ridge=1e-6, value_ridge=1e-9, quantize=bf16_round)
        def actual(x, g, u, w):
            x, g, u, w = [torch.tensor(t, dtype=torch.bfloat16) for t in (x, g, u, w)]
            return F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), w).float().numpy()
        edited = replace(G, U, W, a)
        delta = actual(X, *edited) - actual(X, G, U, W)
        self.assertLess(np.linalg.norm(delta-D)/np.linalg.norm(D), 0.06)
        np.testing.assert_array_equal(actual(N, *edited), actual(N, G, U, W))
        for name in ("gate_rows", "up_rows", "down_columns"):
            np.testing.assert_array_equal(a[name], bf16_round(a[name]))
        self.assertTrue(a["metadata"]["quantized_weights"])

    def test_quantizer_ties_and_signed_values_match_torch(self):
        # BF16 neighbors around 1 differ by 1/128; ties choose an even low bit.
        x = np.array([1.00390625, 1.01171875, -1.00390625, -1.01171875, 0], np.float32)
        expected = np.array([1, 1.015625, -1, -1.015625, 0], np.float32)
        np.testing.assert_array_equal(bf16_round(x), expected)

    def test_invalid_shapes_and_nonfinite_data_rejected(self):
        args = fixture()
        with self.assertRaises(ValueError):
            compile_keyed_memory(*args, locality_weight=0)
        with self.assertRaises(ValueError):
            compile_keyed_memory(*args, units_per_fact=0)
        bad = list(args)
        bad[1] = bad[1][:, :-1]
        with self.assertRaises(ValueError):
            compile_keyed_memory(*bad)
        bad = list(args)
        bad[0] = bad[0].copy()
        bad[0][0, 0] = np.nan
        with self.assertRaises(ValueError):
            compile_keyed_memory(*bad)

    def test_separate_anchor_weights_are_invariant_to_family_duplication(self):
        # Duplicating raw-language rows must not dilute the old guard family,
        # change its relative importance, or change the written function.
        rng = np.random.default_rng(314)
        X = rng.normal(size=(6, 5)).astype(np.float32)
        D = rng.normal(size=(6, 5)).astype(np.float32)
        N = rng.normal(size=(9, 5)).astype(np.float32)
        G = rng.normal(size=(7, 5)).astype(np.float32)
        U = rng.normal(size=(7, 5)).astype(np.float32)
        W = rng.normal(size=(5, 7)).astype(np.float32)
        groups = ['a'] * 3 + ['b'] * 3
        weights = np.r_[np.full(4, 10 / 4), np.full(5, 10 / 5)]
        a = compile_keyed_memory(X, D, groups, N, G, U, W,
                                 anchor_row_weights=weights)
        doubled = np.concatenate([N[:4], np.repeat(N[4:], 3, axis=0)])
        doubled_weights = np.r_[np.full(4, 10 / 4), np.full(15, 10 / 15)]
        b = compile_keyed_memory(X, D, groups, doubled, G, U, W,
                                 anchor_row_weights=doubled_weights)
        np.testing.assert_array_equal(a['units'], b['units'])
        for name in ('gate_rows', 'up_rows', 'down_columns'):
            np.testing.assert_allclose(a[name], b[name], atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(full_mlp(X, *replace(G, U, W, a)),
                                   full_mlp(X, *replace(G, U, W, b)), atol=1e-5)
        self.assertAlmostEqual(a['metadata']['anchor_total_weight'], 20)
        self.assertAlmostEqual(b['metadata']['anchor_total_weight'], 20)

    def test_quiet_unit_selection_respects_anchor_family_weights(self):
        X = np.array([[1, 1]], dtype=np.float32)
        D = np.array([[0.2, -0.2]], dtype=np.float32)
        N = G = U = W = np.eye(2, dtype=np.float32)
        first = compile_keyed_memory(X, D, ['fact'], N, G, U, W,
                                     anchor_row_weights=np.array([100, 1]))
        second = compile_keyed_memory(X, D, ['fact'], N, G, U, W,
                                      anchor_row_weights=np.array([1, 100]))
        self.assertEqual(first['units'].tolist(), [1])
        self.assertEqual(second['units'].tolist(), [0])

    def test_invalid_explicit_anchor_weights_are_rejected(self):
        args = fixture()
        count = len(args[3])
        for weights in (np.ones(count - 1), np.ones((count, 1)),
                        np.zeros(count), np.full(count, -1),
                        np.full(count, np.inf), np.full(count, np.nan)):
            with self.assertRaises(ValueError):
                compile_keyed_memory(*args, anchor_row_weights=weights)

    def test_weighted_value_fit_matches_independent_closed_form(self):
        # One identical input cannot satisfy both an edit and preservation.
        # The independent optimum of (y-1)^2 + 1*y^2 + 8*y^2 is y=0.1.
        X = np.array([[1., 0.]], dtype=np.float32)
        N = np.repeat(X, 2, axis=0)
        G = U = np.zeros((1, 2), dtype=np.float32)
        W = np.zeros((2, 1), dtype=np.float32)
        a = compile_keyed_memory(X, X.copy(), ['fact'], N, G, U, W,
                                 anchor_row_weights=np.array([1., 8.]), value_ridge=1e-12)
        np.testing.assert_allclose(full_mlp(X, *replace(G, U, W, a)),
                                   np.array([[0.1, 0.]]), atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
