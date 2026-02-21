import unittest

import numpy as np

from kr300_param_fit import (
    _build_segment_weights,
    fit_joint_friction_params,
    fit_joint_reflected_inertia,
    select_sample_indices,
)


class TestKr300ParamFit(unittest.TestCase):
    def test_select_sample_indices_reproducible(self):
        a = select_sample_indices(total_steps=1000, sample_size=120, seed=42)
        b = select_sample_indices(total_steps=1000, sample_size=120, seed=42)
        self.assertTrue(np.array_equal(a, b))

    def test_friction_fit_with_freeze_mask(self):
        qdot = np.linspace(-1.0, 1.0, 2000)
        sign_smooth = 50.0
        tau_c_true = 4.0
        b_true = 1.2
        y = tau_c_true * np.tanh(sign_smooth * qdot) + b_true * qdot

        # Freeze tau_c, fit only b.
        tau_c, b = fit_joint_friction_params(
            qdot=qdot,
            residual_tau=y,
            sign_smooth=sign_smooth,
            tau_c_init=tau_c_true,
            b_init=0.0,
            fit_tau_c=False,
            fit_b=True,
        )
        self.assertAlmostEqual(tau_c, tau_c_true, places=10)
        self.assertAlmostEqual(b, b_true, places=6)

    def test_reflected_inertia_fit(self):
        qddot = np.linspace(-2.0, 2.0, 2000)
        J_ref_true = 12.5
        y = J_ref_true * qddot
        J_ref = fit_joint_reflected_inertia(qddot, y, J_ref_init=1.0, fit_enabled=True)
        self.assertAlmostEqual(J_ref, J_ref_true, places=6)

    def test_segment_weight_builder(self):
        qdot = np.zeros((100, 6))
        qddot = np.zeros((100, 6))
        qddot[20:40, :] = 1.5
        info = _build_segment_weights(
            qdot,
            qddot,
            {
                "enabled": True,
                "static_abs_qdot_max": 0.03,
                "static_abs_qddot_max": 0.1,
                "dynamic_abs_qddot_min": 1.0,
                "static_weight": 3.0,
                "dynamic_weight": 2.0,
                "transition_weight": 1.0,
            },
        )
        self.assertTrue(info["enabled"])
        self.assertEqual(info["weights"].shape, (100, 6))
        self.assertGreater(info["segment_counts"]["static"], 0)
        self.assertGreater(info["segment_counts"]["dynamic"], 0)

if __name__ == "__main__":
    unittest.main()
