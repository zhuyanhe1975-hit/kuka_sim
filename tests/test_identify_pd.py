import unittest

import numpy as np

from identify_pd import _design_matrix, select_sample_indices  # type: ignore[attr-defined]


class TestIdentifyPidV2Helpers(unittest.TestCase):
    def test_select_sample_indices_reproducible(self):
        a = select_sample_indices(total_steps=500, sample_size=50, seed=123)
        b = select_sample_indices(total_steps=500, sample_size=50, seed=123)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(a.size, 50)

    def test_design_matrix_pd_pid_shapes(self):
        e = np.linspace(-1.0, 1.0, 100)
        ed = np.linspace(1.0, -1.0, 100)
        X_pd = _design_matrix(e, ed, dt=0.004, model_type="pd")
        X_pid = _design_matrix(e, ed, dt=0.004, model_type="pid")
        self.assertEqual(X_pd.shape, (100, 3))   # e, edot, bias
        self.assertEqual(X_pid.shape, (100, 4))  # e, edot, eint, bias


if __name__ == "__main__":
    unittest.main()
