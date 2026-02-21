import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from kr300_inverse_dynamics import KR300InverseDynamics
from kr300_residual_model import KR300ResidualTransformer, ResidualTransformerConfig


class TestKR300InverseDynamicsResidual(unittest.TestCase):
    def _make_zero_model(self, p: Path):
        cfg = ResidualTransformerConfig(input_dim=54, d_model=32, n_head=4, n_layer=1, max_len=16)
        m = KR300ResidualTransformer(cfg)
        sd = m.state_dict()
        for k in sd:
            sd[k] = torch.zeros_like(sd[k])
        ckpt = {
            "model_cfg": cfg.__dict__,
            "state_dict": sd,
            "window_length": 16,
            "residual_clip_nm": [10, 10, 10, 10, 10, 10],
        }
        torch.save(ckpt, p)

    def test_zero_residual_keeps_output(self):
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "m.pt"
            self._make_zero_model(mp)
            id_pure = KR300InverseDynamics(residual_enabled=False)
            id_res = KR300InverseDynamics(residual_enabled=True, residual_model_path=mp)
            q = np.array([0.2, -0.3, 0.25, 0.1, -0.05, 0.2], dtype=float)
            qdot = np.array([0.1, -0.05, 0.15, 0.05, -0.02, 0.1], dtype=float)
            qddot = np.array([0.2, -0.1, 0.15, 0.05, -0.03, 0.08], dtype=float)
            yp = id_pure.compute(q, qdot, qddot, output_side="motor").tau_total_output
            yr = id_res.compute(q, qdot, qddot, output_side="motor").tau_total_output
            self.assertTrue(np.allclose(yp, yr, atol=1e-8, rtol=1e-8))

    def test_missing_model_fallback(self):
        id_res = KR300InverseDynamics(residual_enabled=True, residual_model_path=Path("/tmp/not_exist.pt"))
        q = np.zeros(6, dtype=float)
        y = id_res.compute(q, q, q, output_side="motor")
        self.assertEqual(y.tau_total_output.shape, (6,))


if __name__ == "__main__":
    unittest.main()

