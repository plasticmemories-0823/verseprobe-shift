"""Small artificial logits for the optional Task 1 postprocessor."""

import unittest

import numpy as np

from reader.calibration import calibrated, fit_offset, held_offsets


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        y = np.tile(np.arange(3), 120)
        z = np.eye(3)[y] + np.array([-0.8, 0.6, 0.2])
        self.y = y
        self.z = z + np.random.default_rng(6).normal(0, 0.3, size=z.shape)
        self.groups = np.repeat([str(i) for i in range(120)], 3)

    def test_offset_is_small_and_zero_sum(self):
        delta = fit_offset(self.z, self.y)
        self.assertAlmostEqual(float(delta.sum()), 0)
        self.assertGreater(delta[0], delta[1])
        present = (self.z.argmax(1) == self.y).mean()
        corrected = ((self.z + delta).argmax(1) == self.y).mean()
        self.assertGreater(corrected, present)
        np.testing.assert_allclose(calibrated(self.z[0], delta), self.z[0] + delta)
        with self.assertRaises(ValueError):
            calibrated(self.z, delta)
        with self.assertRaises(ValueError):
            calibrated(self.z[0], np.ones(3))

    def test_component_is_excluded(self):
        a = held_offsets(self.z, self.y, self.groups)
        changed = self.z.copy()
        changed[:3] *= -200.0
        b = held_offsets(changed, self.y, self.groups)
        np.testing.assert_allclose(a[:3], b[:3], atol=1e-12)
        with self.assertRaises(ValueError):
            held_offsets(self.z, self.y, ["same"] * len(self.y))

    def test_label_mismatch(self):
        with self.assertRaises(ValueError):
            fit_offset(self.z, np.zeros_like(self.y))
        with self.assertRaises(ValueError):
            fit_offset(self.z[:, :2], self.y)


if __name__ == "__main__":
    unittest.main()
