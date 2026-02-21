import unittest

import numpy as np

from kr300_residual_dataset import ResidualDataset, _segment_id, _concat


class TestKR300ResidualDataset(unittest.TestCase):
    def test_segment_id(self):
        self.assertEqual(_segment_id(np.zeros(6), np.zeros(6)), 0)
        self.assertEqual(_segment_id(np.ones(6) * 0.1, np.ones(6) * 0.2), 1)
        self.assertEqual(_segment_id(np.ones(6) * 0.2, np.array([0, 0, 1.2, 0, 0, 0])), 2)
        self.assertEqual(_segment_id(np.ones(6) * 0.2, np.ones(6) * 0.2), 3)

    def test_concat(self):
        a = ResidualDataset(
            x_seq=np.zeros((2, 4, 54), dtype=np.float32),
            y_delta=np.zeros((2, 6), dtype=np.float32),
            segment_id=np.array([0, 1], dtype=np.int64),
            file_ids=np.array([0, 0], dtype=np.int64),
        )
        b = ResidualDataset(
            x_seq=np.zeros((3, 4, 54), dtype=np.float32),
            y_delta=np.zeros((3, 6), dtype=np.float32),
            segment_id=np.array([2, 2, 3], dtype=np.int64),
            file_ids=np.array([1, 1, 1], dtype=np.int64),
        )
        c = _concat([a, b])
        self.assertEqual(c.x_seq.shape, (5, 4, 54))
        self.assertEqual(c.y_delta.shape, (5, 6))
        self.assertEqual(c.segment_id.shape, (5,))
        self.assertEqual(c.file_ids.shape, (5,))


if __name__ == "__main__":
    unittest.main()

