import unittest

import numpy as np

from kr300_alignment import estimate_dt_seconds, shift_inputs_against_output


class TestKr300Alignment(unittest.TestCase):
    def test_estimate_dt_seconds(self):
        t = np.array([0.0, 0.004, 0.008, 0.012])
        self.assertAlmostEqual(estimate_dt_seconds(t), 0.004)

    def test_shift_inputs_against_output(self):
        x = np.array([[10, 11, 12, 13, 14]], dtype=float)
        y = np.array([[20, 21, 22, 23, 24]], dtype=float)
        xs, ys = shift_inputs_against_output(x, y, shift_samples=1)
        self.assertTrue(np.array_equal(xs, np.array([[10, 11, 12, 13]], dtype=float)))
        self.assertTrue(np.array_equal(ys, np.array([[21, 22, 23, 24]], dtype=float)))


if __name__ == "__main__":
    unittest.main()

