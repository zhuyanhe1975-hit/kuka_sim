import unittest

import numpy as np

from kr300_inverse_dynamics import KR300InverseDynamics


class TestKr300InverseDynamics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idyn = KR300InverseDynamics(residual_enabled=False)

    def test_decomposition_sum(self):
        q = np.array([0.2, -0.3, 0.25, 0.1, -0.05, 0.2], dtype=float)
        qdot = np.array([0.1, -0.05, 0.15, 0.05, -0.02, 0.1], dtype=float)
        qddot = np.array([0.2, -0.1, 0.15, 0.05, -0.03, 0.08], dtype=float)
        r = self.idyn.compute(q, qdot, qddot, output_side="joint")
        summed = (
            r.tau_rigid_joint
            + r.tau_reflected_inertia_joint
            + r.tau_friction_joint
            + r.tau_hwc_joint
            + r.tau_payload_joint
        )
        self.assertTrue(np.allclose(summed, r.tau_total_joint, atol=1e-10, rtol=1e-10))
        self.assertTrue(np.allclose(r.tau_total_output, r.tau_total_joint, atol=1e-12, rtol=1e-12))

    def test_output_side_motor_consistency(self):
        q = np.array([0.0, -0.25, 0.3, 0.05, -0.02, 0.1], dtype=float)
        qdot = np.array([0.2, -0.1, 0.15, 0.05, -0.02, 0.1], dtype=float)
        qddot = np.array([0.3, -0.2, 0.1, 0.2, -0.1, 0.15], dtype=float)
        rj = self.idyn.compute(q, qdot, qddot, output_side="joint")
        rm = self.idyn.compute(q, qdot, qddot, output_side="motor")
        tau_joint_rt = self.idyn.drivetrain.tau_motor_to_joint(rm.tau_total_output)
        self.assertTrue(np.allclose(tau_joint_rt, rj.tau_total_joint, atol=1e-8, rtol=1e-8))

    def test_batch_shape(self):
        B = 4
        q = np.zeros((B, 6))
        qdot = np.zeros((B, 6))
        qddot = np.zeros((B, 6))
        out = self.idyn.batch_compute(q, qdot, qddot, output_side="joint")
        self.assertEqual(out["tau_total_output"].shape, (B, 6))
        self.assertEqual(out["tau_total_joint"].shape, (B, 6))


if __name__ == "__main__":
    unittest.main()
