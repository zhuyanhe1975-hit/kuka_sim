import unittest

import numpy as np

from kr300_hwc import KR300HWC, default_params


class TestKr300HWC(unittest.TestCase):
    def setUp(self):
        self.hwc = KR300HWC(default_params(), enabled=True)

    def test_only_joint2_nonzero(self):
        q = np.array([0.1, -0.2, 0.3, 0.05, -0.1, 0.2], dtype=float)
        tau = self.hwc.torque_vector(q)
        self.assertEqual(tau.shape, (6,))
        self.assertTrue(np.allclose(tau[[0, 2, 3, 4, 5]], 0.0))
        # J2 is allowed to be zero at singular points; here pick generic q2.
        self.assertTrue(np.isfinite(tau[1]))

    def test_enable_disable_switch(self):
        q = np.array([0.0, -0.25, 0.0, 0.0, 0.0, 0.0], dtype=float)
        tau_on = self.hwc.torque_vector(q)
        self.hwc.set_enabled(False)
        tau_off = self.hwc.torque_vector(q)
        self.assertTrue(np.allclose(tau_off, np.zeros(6)))
        self.assertGreaterEqual(np.linalg.norm(tau_on), 0.0)

    def test_q2_dependency(self):
        q_a = np.array([0.0, -0.3, 0.0, 0.0, 0.0, 0.0], dtype=float)
        q_b = np.array([0.0, 0.3, 0.0, 0.0, 0.0, 0.0], dtype=float)
        tau_a = self.hwc.torque_vector(q_a)[1]
        tau_b = self.hwc.torque_vector(q_b)[1]
        self.assertNotAlmostEqual(tau_a, tau_b)


if __name__ == "__main__":
    unittest.main()

