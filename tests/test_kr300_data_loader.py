import unittest

import numpy as np

from kr300_data_loader import CanonicalData, deg2rad_array


class TestKr300DataLoader(unittest.TestCase):
    def test_deg2rad_array(self):
        x = np.array([[0.0, 90.0, 180.0]])
        y = deg2rad_array(x)
        self.assertTrue(np.allclose(y, np.array([[0.0, np.pi / 2.0, np.pi]])))

    def test_canonical_shapes_contract(self):
        t = 100
        data = CanonicalData(
            q=np.zeros((6, t)),
            qdot=np.zeros((6, t)),
            qddot=np.zeros((6, t)),
            tau=np.zeros((6, t)),
            tau_ff=np.zeros((6, t)),
            tau_fb=np.zeros((6, t)),
            time=np.arange(t, dtype=float) * 0.004,
            meta={"unit_mode": "rad"},
        )
        self.assertEqual(data.q.shape, (6, t))
        self.assertEqual(data.qdot.shape, (6, t))
        self.assertEqual(data.qddot.shape, (6, t))
        self.assertEqual(data.tau.shape, (6, t))
        self.assertEqual(data.tau_ff.shape, (6, t))
        self.assertEqual(data.tau_fb.shape, (6, t))
        self.assertEqual(data.time.shape, (t,))


if __name__ == "__main__":
    unittest.main()
