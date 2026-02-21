import unittest
from pathlib import Path

import numpy as np

from kr300_payload import KR300PayloadModel, PayloadParams
from kr300_rigid_body_dynamics import KR300RigidBodyDynamics


class TestKr300Payload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        xml = Path(__file__).resolve().parent.parent / "kr300_r2500_ultra_good.xml"
        cls.rbd = KR300RigidBodyDynamics(xml)

    def test_empty_payload_zero_contribution(self):
        m = KR300PayloadModel(enabled=True)
        q = np.array([0.1, -0.1, 0.2, -0.2, 0.1, -0.1], dtype=float)
        qdot = np.zeros(6)
        qddot = np.zeros(6)
        tau_p = m.torque_contribution(self.rbd, q, qdot, qddot)
        self.assertTrue(np.allclose(tau_p, np.zeros(6)))

    def test_runtime_switch_empty_loaded(self):
        payload = PayloadParams(
            mass=12.0,
            com_offset_link6=np.array([0.0, 0.0, 0.2], dtype=float),
            inertia_link6=np.diag([0.08, 0.08, 0.02]).astype(float),
        )
        m = KR300PayloadModel(enabled=True)
        q = np.array([0.2, -0.2, 0.15, 0.1, -0.1, 0.05], dtype=float)
        qdot = np.zeros(6)
        qddot = np.zeros(6)

        tau_empty = m.torque_contribution(self.rbd, q, qdot, qddot)
        m.set_payload(payload)
        tau_loaded = m.torque_contribution(self.rbd, q, qdot, qddot)
        self.assertGreater(np.linalg.norm(tau_loaded - tau_empty), 1e-9)

        m.set_enabled(False)
        tau_disabled = m.torque_contribution(self.rbd, q, qdot, qddot)
        self.assertTrue(np.allclose(tau_disabled, np.zeros(6)))

    def test_inverse_dynamics_reflects_payload_change(self):
        payload = PayloadParams(
            mass=8.0,
            com_offset_link6=np.array([0.0, 0.02, 0.12], dtype=float),
            inertia_link6=np.diag([0.05, 0.04, 0.03]).astype(float),
        )
        m = KR300PayloadModel(enabled=True)
        q = np.array([0.0, -0.25, 0.3, 0.05, -0.02, 0.1], dtype=float)
        qdot = np.array([0.2, -0.1, 0.15, 0.05, -0.02, 0.1], dtype=float)
        qddot = np.array([0.3, -0.2, 0.1, 0.2, -0.1, 0.15], dtype=float)

        tau_base = m.inverse_dynamics_with_payload(self.rbd, q, qdot, qddot)
        m.set_payload(payload)
        tau_loaded = m.inverse_dynamics_with_payload(self.rbd, q, qdot, qddot)
        self.assertGreater(np.linalg.norm(tau_loaded - tau_base), 1e-8)


if __name__ == "__main__":
    unittest.main()

