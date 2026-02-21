import unittest

import torch

from kr300_residual_model import KR300ResidualTransformer, ResidualTransformerConfig


class TestKR300ResidualModel(unittest.TestCase):
    def test_forward_shape(self):
        cfg = ResidualTransformerConfig(input_dim=54, d_model=64, n_head=4, n_layer=2, max_len=16)
        m = KR300ResidualTransformer(cfg)
        x = torch.randn(8, 16, 54)
        y = m(x)
        self.assertEqual(tuple(y.shape), (8, 6))

    def test_length_guard(self):
        cfg = ResidualTransformerConfig(input_dim=54, d_model=32, n_head=4, n_layer=1, max_len=4)
        m = KR300ResidualTransformer(cfg)
        x = torch.randn(2, 5, 54)
        with self.assertRaises(ValueError):
            _ = m(x)


if __name__ == "__main__":
    unittest.main()

