import unittest

import numpy as np

from kr300_friction import KR300FrictionModel, default_params


class TestKr300Friction(unittest.TestCase):
    def setUp(self):
        self.model = KR300FrictionModel(default_params(), enable_stribeck=False)

    def test_components_shape(self):
        qdot = np.array([0.1, -0.2, 0.0, 0.3, -0.1, 0.05], dtype=float)
        c = self.model.components(qdot)
        self.assertEqual(c["tau_total"].shape, (6,))
        self.assertEqual(c["tau_coulomb"].shape, (6,))
        self.assertEqual(c["tau_viscous"].shape, (6,))
        self.assertEqual(c["tau_stribeck"].shape, (6,))

    def test_no_stribeck_when_disabled(self):
        qdot = np.array([0.1, -0.2, 0.0, 0.3, -0.1, 0.05], dtype=float)
        c = self.model.components(qdot)
        self.assertTrue(np.allclose(c["tau_stribeck"], np.zeros(6)))
        self.assertTrue(np.allclose(c["tau_total"], c["tau_coulomb"] + c["tau_viscous"]))

    def test_stribeck_hook_enabled(self):
        m = KR300FrictionModel(default_params(), enable_stribeck=True)
        qdot = np.array([0.02, -0.03, 0.01, 0.04, -0.02, 0.01], dtype=float)
        c = m.components(qdot)
        self.assertTrue(np.any(np.abs(c["tau_stribeck"]) > 0.0))
        self.assertTrue(
            np.allclose(c["tau_total"], c["tau_coulomb"] + c["tau_viscous"] + c["tau_stribeck"])
        )


if __name__ == "__main__":
    unittest.main()

