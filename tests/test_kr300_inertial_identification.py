import unittest

import numpy as np

from kr300_inertial_identification import abc_to_principal, principal_to_abc


class TestKr300InertialIdentification(unittest.TestCase):
    def test_principal_abc_roundtrip(self):
        I = np.array([2.0, 2.5, 3.0], dtype=float)
        abc = principal_to_abc(I)
        I2 = abc_to_principal(abc)
        self.assertTrue(np.all(abc > 0.0))
        self.assertTrue(np.allclose(I, I2, atol=1e-10))

    def test_principal_from_abc_physical(self):
        abc = np.array([0.2, 0.3, 0.4], dtype=float)
        I = abc_to_principal(abc)
        self.assertTrue(np.all(I > 0.0))
        self.assertLessEqual(I[0], I[1] + I[2])
        self.assertLessEqual(I[1], I[0] + I[2])
        self.assertLessEqual(I[2], I[0] + I[1])


if __name__ == "__main__":
    unittest.main()

