#!/usr/bin/env python3
"""Train KR300 transformer residual model (raw-priority)."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from kr300_inverse_dynamics import KR300InverseDynamics
from kr300_residual_dataset import SEGMENT_NAMES, build_residual_train_valid
from kr300_residual_model import KR300ResidualTransformer, ResidualTransformerConfig


def _weighted_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    axis_w: torch.Tensor,
    sample_w: torch.Tensor,
    delta: float = 1.0,
) -> torch.Tensor:
    diff = pred - target
    absd = torch.abs(diff)
    huber = torch.where(absd <= delta, 0.5 * diff * diff, delta * (absd - 0.5 * delta))
    weighted = huber * axis_w.view(1, -1)
    per_sample = weighted.mean(dim=1) * sample_w
    return per_sample.mean()


def _segment_sample_weights(segment_id: np.ndarray, weights_cfg: dict[str, float]) -> np.ndarray:
    name_to_idx = {n: i for i, n in enumerate(SEGMENT_NAMES)}
    out = np.ones_like(segment_id, dtype=np.float32)
    for k, v in weights_cfg.items():
        if k not in name_to_idx:
            continue
        out[segment_id == name_to_idx[k]] = float(v)
    return out


def run_train(config_path: str | Path) -> dict[str, Any]:
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 20260221))
    np.random.seed(seed)
    torch.manual_seed(seed)

    raw_dir = cfg["data"]["raw_data_dir"]
    preprocess_cfg = cfg["data"]["preprocess_config_path"]
    window_length = int(cfg["data"].get("window_length", 16))
    stride = int(cfg["data"].get("stride", 1))
    valid_ratio = float(cfg["data"].get("valid_ratio", 0.1))
    snapshot = cfg["data"].get("physics_param_snapshot", "params/identified_params_hwc_friction_focus_noobs.json")
    xml_path = cfg["data"].get("xml_path", "kr300_r2500_ultra_identified.xml")
    device = str(cfg["train"].get("device", "cuda"))
    if not device.startswith("cuda"):
        raise RuntimeError(
            f"Residual training requires CUDA device, got '{device}'. "
            "Set train.device to 'cuda' or 'cuda:N'."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Residual training requires CUDA, but torch.cuda.is_available() is False.")

    idyn = KR300InverseDynamics(
        xml_path=xml_path,
        param_snapshot_path=snapshot,
        residual_enabled=False,
    )
    train_ds, valid_ds, meta = build_residual_train_valid(
        raw_dir=raw_dir,
        idyn=idyn,
        preprocess_cfg_path=preprocess_cfg,
        window_length=window_length,
        stride=stride,
        valid_ratio=valid_ratio,
        seed=seed,
        valid_files=cfg["data"].get("valid_files"),
        test_files=cfg["data"].get("test_files"),
    )

    model_cfg = ResidualTransformerConfig(
        input_dim=meta["feature_dim"],
        d_model=int(cfg["model"]["d_model"]),
        n_head=int(cfg["model"]["n_head"]),
        n_layer=int(cfg["model"]["n_layer"]),
        dropout=float(cfg["model"]["dropout"]),
        max_len=max(window_length, int(cfg["model"].get("max_len", window_length))),
        output_dim=6,
    )
    model = KR300ResidualTransformer(model_cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"].get("weight_decay", 1e-4)),
    )

    bs = int(cfg["train"]["batch_size"])
    train_sw = _segment_sample_weights(train_ds.segment_id, cfg["train"]["segment_weights"])
    valid_sw = _segment_sample_weights(valid_ds.segment_id, cfg["train"]["segment_weights"])
    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(train_ds.x_seq, dtype=torch.float32),
            torch.tensor(train_ds.y_delta, dtype=torch.float32),
            torch.tensor(train_sw, dtype=torch.float32),
        ),
        batch_size=bs,
        shuffle=True,
    )
    valid_loader = DataLoader(
        TensorDataset(
            torch.tensor(valid_ds.x_seq, dtype=torch.float32),
            torch.tensor(valid_ds.y_delta, dtype=torch.float32),
            torch.tensor(valid_sw, dtype=torch.float32),
        ),
        batch_size=bs,
        shuffle=False,
    )

    axis_w = np.asarray(cfg["train"]["axis_weights"], dtype=np.float32)
    axis_w_t = torch.tensor(axis_w, dtype=torch.float32, device=device)
    max_epochs = int(cfg["train"]["epochs"])
    patience = int(cfg["train"]["early_stop_patience"])
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    bad = 0
    hist = []
    for ep in range(max_epochs):
        model.train()
        tr_losses = []
        for xb, yb, wb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            wb = wb.to(device)
            pred = model(xb)
            loss = _weighted_huber(pred, yb, axis_w_t, wb, delta=float(cfg["train"].get("huber_delta", 1.0)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"].get("grad_clip", 1.0)))
            opt.step()
            tr_losses.append(float(loss.item()))
        model.eval()
        va_losses = []
        with torch.no_grad():
            for xb, yb, wb in valid_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                wb = wb.to(device)
                pred = model(xb)
                loss = _weighted_huber(pred, yb, axis_w_t, wb, delta=float(cfg["train"].get("huber_delta", 1.0)))
                va_losses.append(float(loss.item()))
        tr = float(np.mean(tr_losses)) if tr_losses else 0.0
        va = float(np.mean(va_losses)) if va_losses else 0.0
        hist.append({"epoch": ep + 1, "train_loss": tr, "valid_loss": va})
        if va < best_val:
            best_val = va
            best_epoch = ep + 1
            bad = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is None:
        raise RuntimeError("Residual training failed to produce any checkpoint")

    out_model = Path(cfg["outputs"]["model_path"])
    out_report_json = Path(cfg["outputs"]["report_json"])
    out_report_md = Path(cfg["outputs"]["report_md"])
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_report_json.parent.mkdir(parents=True, exist_ok=True)
    out_report_md.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_cfg": model_cfg.__dict__,
        "state_dict": best_state,
        "window_length": window_length,
        "feature_schema_version": "kr300_residual_features_v1",
        "residual_clip_nm": cfg["safety"]["residual_clip_nm"],
    }
    torch.save(ckpt, out_model)

    cfg_hash = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    preprocess_hash = hashlib.sha256(Path(preprocess_cfg).read_bytes()).hexdigest()
    model_hash = hashlib.sha256(out_model.read_bytes()).hexdigest()
    result = {
        "config_path": str(cfg_path),
        "model_path": str(out_model),
        "metrics": {
            "best_valid_loss": best_val,
            "best_epoch": best_epoch,
            "num_epochs_ran": len(hist),
        },
        "dataset": meta,
        "history_tail": hist[-10:],
        "repro_signature": {
            "config_sha256": cfg_hash,
            "preprocess_config_sha256": preprocess_hash,
            "model_sha256": model_hash,
        },
    }
    out_report_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md = [
        "# Residual Transformer 训练报告（noobs）",
        "",
        f"- 配置：`{cfg_path}`",
        f"- 模型：`{out_model}`",
        f"- best valid loss: {best_val:.6f}",
        f"- best epoch: {best_epoch}",
        f"- 训练样本数：{meta['num_samples_train']}",
        f"- 验证样本数：{meta['num_samples_valid']}",
        f"- 特征维度：{meta['feature_dim']}",
        f"- 复现签名：`{result['repro_signature']}`",
        "",
        f"- 机器可读：`{out_report_json}`",
    ]
    out_report_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return result


def main() -> None:
    root = Path(__file__).resolve().parent
    cfg = root / "configs/residual_noobs_transformer.json"
    result = run_train(cfg)
    print(f"[residual-train] wrote model: {result['model_path']}")
    print(f"[residual-train] best_valid_loss={result['metrics']['best_valid_loss']:.6f}")


if __name__ == "__main__":
    main()
