#!/usr/bin/env python3
"""Build T4.2 engineering metrics report (per-joint + average NRMSE/R2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import hashlib
import importlib.util

import numpy as np
import scipy.io as sio

from kr300_inverse_dynamics import KR300InverseDynamics
from kr300_preprocess import load_preprocess_config, preprocess_signals


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = float(np.std(y_true))
    return rmse / denom if denom > 1e-12 else 0.0


def _stack_joint_side_measurement(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    q_meas = np.vstack([m["q_se_meas"][0:3, :], m["q_mot_meas"][3:6, :]]).astype(float)
    qd_meas = np.vstack([m["qd_se_meas"][0:3, :], m["qd_mot_meas"][3:6, :]]).astype(float)
    return q_meas, qd_meas


def _load_test_files(raw_dir: Path, num_test_files: int = 3) -> list[Path]:
    files = sorted(raw_dir.glob("recording_*.mat"))
    if len(files) <= num_test_files:
        raise ValueError("Not enough files for test split")
    return files[-num_test_files:]


def _segment_masks(qdot: np.ndarray, qddot: np.ndarray) -> dict[str, np.ndarray]:
    static = (np.abs(qdot) <= 0.03) & (np.abs(qddot) <= 0.10)
    low_speed = (np.abs(qdot) <= 0.15) & (np.abs(qddot) <= 0.5) & (~static)
    dynamic = np.abs(qddot) >= 1.0
    transition = ~(static | low_speed | dynamic)
    return {"static": static, "low_speed": low_speed, "dynamic": dynamic, "transition": transition}


def _segment_joint_nrmse(y_true_files: list[np.ndarray], y_pred_files: list[np.ndarray], masks: list[np.ndarray]) -> float | None:
    ys = []
    ps = []
    for i in range(len(y_true_files)):
        m = masks[i]
        if np.any(m):
            ys.append(y_true_files[i][m])
            ps.append(y_pred_files[i][m])
    if not ys:
        return None
    yt = np.concatenate(ys)
    yp = np.concatenate(ps)
    return nrmse(yt, yp)


def compute_inverse_dynamics_metrics(
    raw_dir: Path,
    param_snapshot: Path,
    preprocess_cfg_path: Path,
    residual_enabled: bool,
) -> dict[str, Any]:
    """Compute per-joint metrics for tau_meas using current inverse dynamics aggregator."""
    idyn = KR300InverseDynamics(param_snapshot_path=param_snapshot, residual_enabled=residual_enabled)
    preprocess_cfg = load_preprocess_config(preprocess_cfg_path)
    test_files = _load_test_files(raw_dir, num_test_files=3)

    y_true_all = [[] for _ in range(6)]
    y_pred_all = [[] for _ in range(6)]
    seg_masks_files: list[dict[str, np.ndarray]] = []

    for p in test_files:
        m = sio.loadmat(str(p))
        q_deg, qd_deg = _stack_joint_side_measurement(m)
        t = np.ravel(m["time"].astype(float))
        q_rad = np.deg2rad(q_deg)
        qdot_rad = np.deg2rad(qd_deg)
        tau_meas = m["tau_meas"].astype(float)
        q_f, qdot_f, qddot_f, tau_f, _ = preprocess_signals(
            q=q_rad,
            qdot=qdot_rad,
            tau_meas_motor=tau_meas,
            time_s=t,
            cfg=preprocess_cfg,
        )
        seg_masks_files.append(_segment_masks(qdot_f.T, qddot_f.T))

        q = q_f.T
        qdot = qdot_f.T
        qddot = qddot_f.T
        tau_true = tau_f.T
        tau_pred = idyn.batch_compute(
            q,
            qdot,
            qddot,
            output_side="motor",
        )["tau_total_output"]

        for j in range(6):
            y_true_all[j].append(tau_true[:, j])
            y_pred_all[j].append(tau_pred[:, j])

    per_joint = []
    for j in range(6):
        yt = np.concatenate(y_true_all[j])
        yp = np.concatenate(y_pred_all[j])
        per_joint.append(
            {
                "joint_index_1based": j + 1,
                "r2": r2_score(yt, yp),
                "nrmse": nrmse(yt, yp),
            }
        )
    avg_r2 = float(np.mean([r["r2"] for r in per_joint]))
    avg_nrmse = float(np.mean([r["nrmse"] for r in per_joint]))
    segment_metrics: dict[str, Any] = {}
    for seg in ("static", "low_speed", "dynamic", "transition"):
        per_joint_seg = []
        for j in range(6):
            n = _segment_joint_nrmse(
                y_true_files=y_true_all[j],
                y_pred_files=y_pred_all[j],
                masks=[seg_masks_files[k][seg][:, j] for k in range(len(seg_masks_files))],
            )
            per_joint_seg.append({"joint_index_1based": j + 1, "nrmse": n})
        valid = [x["nrmse"] for x in per_joint_seg if x["nrmse"] is not None]
        segment_metrics[seg] = {
            "per_joint": per_joint_seg,
            "avg_nrmse": float(np.mean(valid)) if valid else None,
        }

    return {
        "mode": "prediction (single-step inverse dynamics replay)",
        "residual_enabled": bool(residual_enabled),
        "target": "motor torque tau_meas (Nm)",
        "split_policy": "sorted_files_tail_as_test (3 files)",
        "files": [p.name for p in test_files],
        "param_snapshot": str(param_snapshot),
        "preprocess_config_path": str(preprocess_cfg_path),
        "repro_signature": {
            "param_snapshot_sha256": hashlib.sha256(param_snapshot.read_bytes()).hexdigest(),
            "preprocess_config_sha256": hashlib.sha256(preprocess_cfg_path.read_bytes()).hexdigest(),
            "test_files_sha256": hashlib.sha256(",".join([p.name for p in test_files]).encode("utf-8")).hexdigest(),
            "residual_model_sha256": (
                hashlib.sha256(idyn.residual_model_path.read_bytes()).hexdigest()
                if residual_enabled and getattr(idyn, "residual_model_path", None) is not None and idyn.residual_model_path.exists()
                else None
            ),
        },
        "per_joint": per_joint,
        "segment_metrics": segment_metrics,
        "avg_r2": avg_r2,
        "avg_nrmse": avg_nrmse,
    }


def load_pd_metrics(pd_json_path: Path) -> dict[str, Any]:
    obj = json.loads(pd_json_path.read_text(encoding="utf-8"))
    per_joint = [
        {
            "joint_index_1based": r["joint_index_1based"],
            "r2": r["test_r2"],
            "nrmse": r["test_nrmse"],
        }
        for r in obj["joint_results"]
    ]
    return {
        "mode": "prediction (feedback PD replay)",
        "target": "feedback torque tau_fb_meas (Nm)",
        "split_policy": "sorted_files_tail_as_test (3 files)",
        "files": obj["test_files"],
        "per_joint": per_joint,
        "avg_r2": float(obj["avg_metrics"]["test_r2"]),
        "avg_nrmse": float(obj["avg_metrics"]["test_nrmse"]),
    }


def main():
    root = Path(__file__).resolve().parent
    raw_dir = Path("/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data")
    pd_json = root / "identified_pd.json"
    param_snapshot = root / "params/identified_params_hwc_friction_focus_noobs.json"
    preprocess_cfg = root / "configs/preprocess_noobs.json"
    xml_path = root / "kr300_r2500_ultra_identified.xml"

    pd_metrics = load_pd_metrics(pd_json)
    spec = importlib.util.spec_from_file_location(
        "eval_xml",
        str(root / "scripts/eval_identified_xml_vs_real.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    eval_res = mod.run_eval(raw_dir, xml_path, param_snapshot, preprocess_cfg, num_test_files=3)
    id_metrics = {
        "mode": "prediction (single-step inverse dynamics replay)",
        "residual_enabled": True,
        "target": "motor torque tau_meas (Nm)",
        "split_policy": "sorted_files_tail_as_test (3 files)",
        "files": eval_res["test_files"],
        "param_snapshot": str(param_snapshot),
        "preprocess_config_path": str(preprocess_cfg),
        "repro_signature": eval_res["repro_signature"],
        "per_joint": eval_res["tau_meas_motor_comparison"]["per_joint"],
        "segment_metrics": eval_res["tau_meas_motor_segmented"],
        "avg_r2": eval_res["tau_meas_motor_comparison"]["avg_r2"],
        "avg_nrmse": eval_res["tau_meas_motor_comparison"]["avg_nrmse"],
    }
    id_metrics_pure = {
        "mode": "prediction (single-step inverse dynamics replay)",
        "residual_enabled": False,
        "target": "motor torque tau_meas (Nm)",
        "split_policy": "sorted_files_tail_as_test (3 files)",
        "files": eval_res["test_files"],
        "param_snapshot": str(param_snapshot),
        "preprocess_config_path": str(preprocess_cfg),
        "repro_signature": eval_res["repro_signature"],
        "per_joint": eval_res["tau_meas_motor_comparison_pure_physics"]["per_joint"],
        "segment_metrics": eval_res["tau_meas_motor_segmented_pure_physics"],
        "avg_r2": eval_res["tau_meas_motor_comparison_pure_physics"]["avg_r2"],
        "avg_nrmse": eval_res["tau_meas_motor_comparison_pure_physics"]["avg_nrmse"],
    }

    report_md = root / "reports/engineering_1_0_metrics_noobs.md"
    report_json = root / "reports/engineering_1_0_metrics_noobs.json"
    report_md.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "pd_feedback_replay": pd_metrics,
        "inverse_dynamics_replay": id_metrics,
        "inverse_dynamics_replay_pure_physics": id_metrics_pure,
        "data_usage": {
            "raw_only_fields_used": [
                "q_se_meas",
                "q_mot_meas",
                "qd_se_meas",
                "qd_mot_meas",
                "tau_meas",
                "tau_fb_meas"
            ],
            "used_raw_only_fields": True,
        },
    }
    report_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Engineering 1.0 基准指标报告",
        "",
        "## 评估设置",
        "- 模式1：PD 反馈回放（prediction）",
        "- 模式2：逆动力学回放（prediction）",
        "- 单位：扭矩 Nm",
        "- 数据切分：`sorted_files_tail_as_test`（3 个测试文件）",
        "- 是否使用 raw-only 字段：**是**",
        "- 使用字段：`q_se_meas`, `q_mot_meas`, `qd_se_meas`, `qd_mot_meas`, `tau_meas`, `tau_fb_meas`",
        "",
        "## 指标定义",
        "- 每轴与全轴平均均报告 `R^2` 与 `NRMSE`。",
        "",
        "## A. PD 反馈回放（target = tau_fb_meas）",
        f"- 平均 R2: {pd_metrics['avg_r2']:.6f}",
        f"- 平均 NRMSE: {pd_metrics['avg_nrmse']:.6f}",
        "- 每轴：",
    ]
    for r in pd_metrics["per_joint"]:
        lines.append(f"  - J{r['joint_index_1based']}: R2={r['r2']:.6f}, NRMSE={r['nrmse']:.6f}")

    lines += [
        "",
        "## B. 逆动力学回放（target = tau_meas）",
        f"- pure physics 平均 NRMSE: {id_metrics_pure['avg_nrmse']:.6f}",
        f"- physics+residual 平均 NRMSE: {id_metrics['avg_nrmse']:.6f}",
        f"- 平均 R2: {id_metrics['avg_r2']:.6f}",
        f"- 平均 NRMSE: {id_metrics['avg_nrmse']:.6f}",
        f"- 预处理配置：`{id_metrics['preprocess_config_path']}`",
        f"- 复现签名：`{id_metrics['repro_signature']}`",
        "- 每轴：",
    ]
    for r in id_metrics["per_joint"]:
        lines.append(f"  - J{r['joint_index_1based']}: R2={r['r2']:.6f}, NRMSE={r['nrmse']:.6f}")
    lines.append("- 分段平均 NRMSE：")
    for seg in ("static", "low_speed", "dynamic", "transition"):
        lines.append(f"  - {seg}: {id_metrics['segment_metrics'][seg]['avg_nrmse']}")

    lines += [
        "",
        f"- 机器可读：`{report_json}`",
    ]
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[T4.2] wrote: {report_md}")
    print(f"[T4.2] wrote: {report_json}")


if __name__ == "__main__":
    main()
