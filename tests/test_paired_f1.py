import unittest

import numpy as np

from study.paired_f1 import paired_delta


class PairedF1Tests(unittest.TestCase):
    def test_exact_triangle(self):
        g = np.repeat(np.arange(6), 3)
        truth = np.tile(np.arange(3), 6)
        result = paired_delta(g, truth, (truth + 1) % 3, truth, blocks=2)
        self.assertEqual(result["difference"], 1.0)
        self.assertEqual(result["fixed_fit_interval_95"], [1.0, 1.0])
        self.assertEqual(result["gained"], 18)
        self.assertEqual(result["lost"], 0)

    def test_imbalance_and_completeness(self):
        g = np.repeat(np.arange(6), 6)
        truth = np.tile([0, 1, 1, 1, 1, 1], 6)
        pred = np.ones_like(truth)
        result = paired_delta(g, truth, pred, pred, balanced=True, blocks=1)
        self.assertAlmostEqual(result["baseline"], 1 / 3)
        self.assertEqual(result["fixed_fit_interval_95"], [0.0, 0.0])
        with self.assertRaises(ValueError):
            paired_delta(np.arange(len(g)), truth, pred, pred)
        with self.assertRaises(ValueError):
            paired_delta(g, truth, pred + 2, pred)


if __name__ == "__main__":
    unittest.main()
