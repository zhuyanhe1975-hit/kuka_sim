#!/usr/bin/env python3
"""Build preprocess quality gate report for noobs pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import hashlib
import sys

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kr300_preprocess import load_preprocess_config, preprocess_signals


def _stack_joint_side_measurement(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    q_meas = np.vstack([m["q_se_meas"][0:3, :], m["q_mot_meas"][3:6, :]]).astype(float)
    qd_meas = np.vstack([m["qd_se_meas"][0:3, :], m["qd_mot_meas"][3:6, :]]).astype(float)
    return q_meas, qd_meas


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def _dom_freq_hz(x: np.ndarray, fs_hz: float) -> float:
    xx = np.asarray(x, dtype=float).reshape(-1)
    if xx.size < 8:
        return 0.0
    xx = xx - float(np.mean(xx))
    spec = np.abs(np.fft.rfft(xx))
    freqs = np.fft.rfftfreq(xx.size, d=1.0 / max(fs_hz, 1e-9))
    if spec.size <= 1:
        return 0.0
    idx = int(np.argmax(spec[1:]) + 1)
    return float(freqs[idx])


def _as_joint_rows(name: str, before: np.ndarray, after: np.ndarray, fs_hz: float) -> list[dict]:
    rows = []
    for j in range(6):
        rows.append(
            {
                "joint_index_1based": j + 1,
                "signal": name,
                "rms_before": _rms(before[j]),
                "rms_after": _rms(after[j]),
                "dominant_freq_before_hz": _dom_freq_hz(before[j], fs_hz),
                "dominant_freq_after_hz": _dom_freq_hz(after[j], fs_hz),
            }
        )
    return rows


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = Path("/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data")
    preprocess_cfg_path = root / "configs/preprocess_noobs.json"
    report_md = root / "reports/preprocess_quality_noobs.md"
    report_json = root / "reports/preprocess_quality_noobs.json"
    preprocess_cfg = load_preprocess_config(preprocess_cfg_path)

    files = sorted(raw_dir.glob("recording_*.mat"))
    if len(files) < 3:
        raise ValueError(f"Not enough files in {raw_dir}")
    test_files = files[-3:]

    all_rows = []
    repaired_total = 0
    clipped_total = 0
    sample_total = 0
    qddot_amp = []

    for p in test_files:
        m = sio.loadmat(str(p))
        q_deg, qd_deg = _stack_joint_side_measurement(m)
        t = np.ravel(m["time"].astype(float)).astype(float)
        q = np.deg2rad(q_deg)
        qdot = np.deg2rad(qd_deg)
        tau = m["tau_meas"].astype(float)
        q_f, qdot_f, qddot_f, tau_f, summary = preprocess_signals(
            q=q,
            qdot=qdot,
            tau_meas_motor=tau,
            time_s=t,
            cfg=preprocess_cfg,
        )
        dt = float(summary["dt_seconds_used"])
        fs = 1.0 / max(dt, 1e-9)
        qddot_raw = np.gradient(qdot, dt, axis=1)
        all_rows.extend(_as_joint_rows("qdot", qdot, qdot_f, fs))
        all_rows.extend(_as_joint_rows("tau_meas", tau, tau_f, fs))
        all_rows.extend(_as_joint_rows("qddot", qddot_raw, qddot_f, fs))
        for j in range(6):
            den = _rms(qdot_f[j])
            qddot_amp.append(_rms(qddot_f[j]) / den if den > 1e-9 else 0.0)
        repaired_total += int(summary.get("nan_repaired_qdot", 0)) + int(summary.get("nan_repaired_tau", 0))
        clipped_total += int(summary.get("outliers_clipped_qdot", 0)) + int(summary.get("outliers_clipped_tau", 0))
        sample_total += int(q.shape[0] * q.shape[1] * 2)

    outlier_ratio = float(clipped_total / sample_total) if sample_total > 0 else 0.0
    payload = {
        "preprocess_config_path": str(preprocess_cfg_path),
        "preprocess_config_sha256": hashlib.sha256(preprocess_cfg_path.read_bytes()).hexdigest(),
        "test_files": [p.name for p in test_files],
        "nan_repaired_total": repaired_total,
        "outliers_clipped_total": clipped_total,
        "outlier_ratio": outlier_ratio,
        "qddot_noise_amplification": {
            "mean": float(np.mean(qddot_amp)) if qddot_amp else 0.0,
            "p95": float(np.quantile(qddot_amp, 0.95)) if qddot_amp else 0.0,
            "max": float(np.max(qddot_amp)) if qddot_amp else 0.0,
        },
        "joint_rows": all_rows,
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# noobs 预处理质量报告",
        "",
        f"- 预处理配置：`{preprocess_cfg_path}`",
        f"- 配置哈希：`{payload['preprocess_config_sha256']}`",
        f"- 测试文件：{', '.join(payload['test_files'])}",
        f"- NaN/Inf 修复总数：{payload['nan_repaired_total']}",
        f"- 异常点裁剪总数：{payload['outliers_clipped_total']}",
        f"- 异常样本占比：{payload['outlier_ratio']:.6f}",
        "",
        "## qddot 噪声放大监控（RMS(qddot)/RMS(qdot)）",
        f"- mean: {payload['qddot_noise_amplification']['mean']:.6f}",
        f"- p95: {payload['qddot_noise_amplification']['p95']:.6f}",
        f"- max: {payload['qddot_noise_amplification']['max']:.6f}",
        "",
        "## 每轴信号质量（RMS + 主峰频率）",
    ]
    for row in all_rows:
        lines.append(
            f"- {row['signal']} J{row['joint_index_1based']}: "
            f"RMS {row['rms_before']:.6f}->{row['rms_after']:.6f}, "
            f"peakHz {row['dominant_freq_before_hz']:.4f}->{row['dominant_freq_after_hz']:.4f}"
        )
    lines += ["", f"- 机器可读：`{report_json}`"]
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[preprocess-quality] wrote: {report_md}")
    print(f"[preprocess-quality] wrote: {report_json}")


if __name__ == "__main__":
    main()
