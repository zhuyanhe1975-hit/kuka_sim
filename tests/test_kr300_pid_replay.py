import unittest

import numpy as np

from kr300_pid_replay import JointPID, replay_feedback_tau


class TestKr300PidReplay(unittest.TestCase):
    def test_pd_replay_no_integral(self):
        T = 100
        q_ref = np.ones((6, T)) * 0.2
        q_meas = np.ones((6, T)) * 0.1
        qd_ref = np.ones((6, T)) * 0.05
        qd_meas = np.ones((6, T)) * 0.02
        pid = [JointPID(kp=10.0, kd=2.0, ki=0.0, bias=1.0) for _ in range(6)]
        tau = replay_feedback_tau(q_ref, q_meas, qd_ref, qd_meas, dt=0.004, pid=pid)
        expected = 10.0 * 0.1 + 2.0 * 0.03 + 1.0
        self.assertTrue(np.allclose(tau, expected))

    def test_pid_replay_with_integral(self):
        T = 50
        q_ref = np.ones((6, T)) * 0.1
        q_meas = np.zeros((6, T))
        qd_ref = np.zeros((6, T))
        qd_meas = np.zeros((6, T))
        pid = [JointPID(kp=0.0, kd=0.0, ki=1.0, bias=0.0) for _ in range(6)]
        tau = replay_feedback_tau(q_ref, q_meas, qd_ref, qd_meas, dt=0.01, pid=pid)
        # final integral = 0.1 * 50 * 0.01 = 0.05
        self.assertAlmostEqual(float(tau[0, -1]), 0.05, places=10)


if __name__ == "__main__":
    unittest.main()

