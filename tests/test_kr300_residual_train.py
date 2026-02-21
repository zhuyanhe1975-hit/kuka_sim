import json
import tempfile
import unittest
from pathlib import Path

from kr300_residual_train import run_train


class TestKR300ResidualTrain(unittest.TestCase):
    def test_requires_cuda_device(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "seed": 1,
                "data": {
                    "raw_data_dir": "/tmp/unused",
                    "preprocess_config_path": "configs/preprocess_noobs.json",
                    "physics_param_snapshot": "params/identified_params_hwc_friction_focus_noobs.json",
                    "xml_path": "kr300_r2500_ultra_identified.xml",
                    "window_length": 8,
                    "stride": 10,
                    "valid_ratio": 0.1,
                },
                "model": {"d_model": 32, "n_head": 4, "n_layer": 1, "dropout": 0.1, "max_len": 8},
                "train": {
                    "device": "cpu",
                    "batch_size": 4,
                    "lr": 1e-3,
                    "weight_decay": 1e-4,
                    "epochs": 1,
                    "early_stop_patience": 1,
                    "huber_delta": 1.0,
                    "grad_clip": 1.0,
                    "axis_weights": [1, 1, 1, 1, 1, 1],
                    "segment_weights": {"static": 1.0, "low_speed": 1.0, "dynamic": 1.0, "transition": 1.0},
                },
                "safety": {"residual_clip_nm": [1, 1, 1, 1, 1, 1]},
                "outputs": {
                    "model_path": str(Path(td) / "m.pt"),
                    "report_json": str(Path(td) / "r.json"),
                    "report_md": str(Path(td) / "r.md"),
                },
            }
            p = Path(td) / "cfg.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_train(p)


if __name__ == "__main__":
    unittest.main()

