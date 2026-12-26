"""Synthetic evidence for the training-only ranking and single-passage gate."""

import unittest
from types import SimpleNamespace

import numpy as np

from reader.reliability import Fusion, crossfit, fit_fusion

try:
    import torch
except ModuleNotFoundError:
    torch = None


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.y = np.tile(np.arange(3), 150)
        self.groups = np.repeat([str(i) for i in range(150)], 3)
        rng = np.random.default_rng(504)
        signal = np.eye(3)[self.y]
        self.a = (
            signal + np.array([-1.0, 0.7, 0.3]) + rng.normal(0, 0.42, size=signal.shape)
        )
        self.b = rng.normal(0, 0.65, size=signal.shape)

    def test_uninformative_reader_is_downweighted(self):
        estimate = fit_fusion(self.a, self.b, self.y)
        self.assertGreater(estimate.weights[0], 0.8)
        self.assertAlmostEqual(sum(estimate.weights), 1)
        self.assertAlmostEqual(sum(estimate.offset), 0)
        value = estimate.one(self.a[0], self.b[0])
        np.testing.assert_allclose(
            value,
            estimate.weights[0] * self.a[0]
            + estimate.weights[1] * self.b[0]
            + estimate.offset,
        )
        with self.assertRaises(ValueError):
            estimate.one(self.a, self.b)
        with self.assertRaises(ValueError):
            Fusion((0.5, 0.4), (0.0, 0.0, 0.0))

    def test_single_ablation(self):
        model = fit_fusion(self.a, self.b, self.y, single=True)
        self.assertEqual(model.weights, (1.0, 0.0))
        np.testing.assert_array_equal(
            model.one(self.a[0], self.b[0]), model.one(self.a[0], 1000 * self.b[0])
        )

    def test_held_group_labels_do_not_enter_their_prediction(self):
        logits = crossfit(self.a, self.b, self.y, self.groups)
        y1 = self.y.copy()
        y1[:3] = [1, 2, 0]
        changed = crossfit(self.a, self.b, y1, self.groups)
        np.testing.assert_allclose(logits[:3], changed[:3], atol=1e-11)

    @unittest.skipIf(torch is None, "optional reader environment")
    def test_live_path_reads_only_its_argument(self):
        from reader.verified import VerifiedReader

        seen = []

        def predict(t):
            seen.append(t)
            return np.eye(3)[len(t) % 3]

        model = object.__new__(VerifiedReader)
        model.members = [
            SimpleNamespace(scores=predict),
            SimpleNamespace(scores=predict),
        ]
        model.weights = Fusion((0.7, 0.3), (0.0, 0.0, 0.0))
        self.assertEqual([model.predict(t) for t in ("a", "ab", "a")], [1, 2, 1])
        self.assertEqual(seen, ["a", "a", "ab", "ab", "a", "a"])
        with self.assertRaises(TypeError):
            model.predict(["sample"])


if __name__ == "__main__":
    unittest.main()
