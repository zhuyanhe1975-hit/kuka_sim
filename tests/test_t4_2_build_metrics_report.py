import unittest
from pathlib import Path

from t4_2_build_metrics_report import load_pd_metrics


class TestT42BuildMetricsReport(unittest.TestCase):
    def test_load_pd_metrics_shape(self):
        p = Path(__file__).resolve().parent.parent / "identified_pd.json"
        metrics = load_pd_metrics(p)
        self.assertIn("per_joint", metrics)
        self.assertEqual(len(metrics["per_joint"]), 6)
        self.assertIn("avg_r2", metrics)
        self.assertIn("avg_nrmse", metrics)


if __name__ == "__main__":
    unittest.main()

