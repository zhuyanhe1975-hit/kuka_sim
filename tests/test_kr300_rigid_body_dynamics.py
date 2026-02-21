import unittest
from pathlib import Path

import numpy as np

try:
    from kr300_rigid_body_dynamics import KR300RigidBodyDynamics
except Exception:  # pragma: no cover
    KR300RigidBodyDynamics = None


@unittest.skipIf(KR300RigidBodyDynamics is None, "MuJoCo/runtime not available")
class TestKr300RigidBodyDynamics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        xml = Path(__file__).resolve().parent.parent / "kr300_r2500_ultra_good.xml"
        cls.rbd = KR300RigidBodyDynamics(xml)

    def test_mass_matrix_symmetry(self):
        q = np.array([0.2, -0.1, 0.3, -0.2, 0.15, -0.05], dtype=float)
        M = self.rbd.mass_matrix(q)
        sym_err = np.max(np.abs(M - M.T))
        self.assertLessEqual(sym_err, 1e-6)

    def test_zero_velocity_gravity_sanity(self):
        q = np.array([0.1, -0.2, 0.3, 0.05, -0.1, 0.2], dtype=float)
        qdot = np.zeros(6)
        qddot = np.zeros(6)
        tau = self.rbd.inverse_dynamics_layer1(q, qdot, qddot)
        g = self.rbd.gravity_vector(q)
        self.assertTrue(np.allclose(tau, g, atol=1e-8, rtol=1e-8))

    def test_batch_api_shape(self):
        q = np.zeros((3, 6))
        qdot = np.zeros((3, 6))
        qddot = np.zeros((3, 6))
        tau = self.rbd.batch_inverse_dynamics_layer1(q, qdot, qddot)
        self.assertEqual(tau.shape, (3, 6))


if __name__ == "__main__":
    unittest.main()

