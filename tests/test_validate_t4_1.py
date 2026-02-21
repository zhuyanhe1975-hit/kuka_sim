import unittest

from validate_t4_1 import run_validation


class TestValidateT41(unittest.TestCase):
    def test_validation_outputs_required_keys(self):
        raw_dir = "/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data"
        result = run_validation(raw_dir, n_samples=40, seed=123)
        self.assertIn("checks", result)
        self.assertIn("inverse_torque_validation", result["checks"])
        self.assertIn("zero_velocity_gravity_test", result["checks"])
        self.assertIn("energy_consistency_test", result["checks"])
        self.assertIn("mass_matrix_symmetry_test", result["checks"])


if __name__ == "__main__":
    unittest.main()

