import unittest

import numpy as np

from kr300_drive_train import KR300DriveTrain, default_params


class TestKr300DriveTrain(unittest.TestCase):
    def setUp(self):
        self.dt = KR300DriveTrain(default_params())

    def test_reflected_inertia_formula(self):
        p = self.dt.params
        expected = p.motor_inertia * (p.gear_ratio ** 2)
        self.assertTrue(np.allclose(self.dt.reflected_inertia_joint_side(), expected))

    def test_tau_mapping_round_trip(self):
        tau_j = np.array([10.0, -20.0, 30.0, -4.0, 5.0, -6.0], dtype=float)
        tau_m = self.dt.tau_joint_to_motor(tau_j)
        tau_j_rt = self.dt.tau_motor_to_joint(tau_m)
        self.assertTrue(np.allclose(tau_j, tau_j_rt, atol=1e-10, rtol=1e-10))

    def test_velocity_mapping_round_trip(self):
        qdot_j = np.array([0.1, -0.2, 0.3, -0.4, 0.2, -0.1], dtype=float)
        qdot_m = self.dt.qdot_joint_to_motor(qdot_j)
        qdot_j_rt = self.dt.qdot_motor_to_joint(qdot_m)
        self.assertTrue(np.allclose(qdot_j, qdot_j_rt, atol=1e-12, rtol=1e-12))

    def test_layer1_mass_not_mutated(self):
        M1 = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).astype(float)
        M1_copy = M1.copy()
        M2 = self.dt.augment_mass_matrix_with_reflected_inertia(M1)
        self.assertTrue(np.array_equal(M1, M1_copy), "Layer-1 matrix must not be mutated")
        self.assertTrue(np.all(np.diag(M2) > np.diag(M1)))


if __name__ == "__main__":
    unittest.main()

