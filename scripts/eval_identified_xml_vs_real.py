#!/usr/bin/env python3
"""Evaluate identified XML model against raw benchmark torque data."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
import hashlib

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kr300_inverse_dynamics import KR300InverseDynamics
from kr300_preprocess import load_preprocess_config, preprocess_signals


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    den = float(np.std(y_true))
    e = rmse(y_true, y_pred)
    return e / den if den > 1e-12 else 0.0


def _stack_joint_side_measurement(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    q_meas = np.vstack([m["q_se_meas"][0:3, :], m["q_mot_meas"][3:6, :]]).astype(float)
    qd_meas = np.vstack([m["qd_se_meas"][0:3, :], m["qd_mot_meas"][3:6, :]]).astype(float)
    return q_meas, qd_meas


def _load_test_files(raw_dir: Path, num_test_files: int = 3) -> list[Path]:
    files = sorted(raw_dir.glob("recording_*.mat"))
    if len(files) < num_test_files:
        raise ValueError(f"Not enough files in {raw_dir}")
    return files[-num_test_files:]


def _motor_map_batch(idyn: KR300InverseDynamics, x_joint: np.ndarray) -> np.ndarray:
    return np.vstack([idyn.drivetrain.tau_joint_to_motor(x_joint[i]) for i in range(x_joint.shape[0])])


def _segment_masks(qdot: np.ndarray, qddot: np.ndarray) -> dict[str, np.ndarray]:
    static = (np.abs(qdot) <= 0.03) & (np.abs(qddot) <= 0.10)
    low_speed = (np.abs(qdot) <= 0.15) & (np.abs(qddot) <= 0.5) & (~static)
    dynamic = np.abs(qddot) >= 1.0
    transition = ~(static | low_speed | dynamic)
    return {"static": static, "low_speed": low_speed, "dynamic": dynamic, "transition": transition}


def _collect_segmented_metrics(
    y_true: list[list[np.ndarray]],
    y_pred: list[list[np.ndarray]],
    seg_masks: list[dict[str, np.ndarray]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    out: dict[str, Any] = {}
    ranking: list[dict[str, Any]] = []
    seg_names = ("static", "low_speed", "dynamic", "transition")

    for seg in seg_names:
        per_joint = []
        for j in range(6):
            ys = []
            ps = []
            for k in range(len(y_true[j])):
                m = seg_masks[k][seg][:, j]
                if np.any(m):
                    ys.append(y_true[j][k][m])
                    ps.append(y_pred[j][k][m])
            if not ys:
                per_joint.append(
                    {
                        "joint_index_1based": j + 1,
                        "num_samples": 0,
                        "r2": None,
                        "rmse": None,
                        "nrmse": None,
                    }
                )
                continue
            yt = np.concatenate(ys)
            yp = np.concatenate(ps)
            rr = {
                "joint_index_1based": j + 1,
                "num_samples": int(yt.size),
                "r2": r2_score(yt, yp),
                "rmse": rmse(yt, yp),
                "nrmse": nrmse(yt, yp),
            }
            per_joint.append(rr)
            ranking.append(
                {
                    "segment": seg,
                    "joint_index_1based": j + 1,
                    "num_samples": int(yt.size),
                    "nrmse": rr["nrmse"],
                }
            )

        valid = [r for r in per_joint if r["nrmse"] is not None]
        out[seg] = {
            "per_joint": per_joint,
            "avg_nrmse": float(np.mean([r["nrmse"] for r in valid])) if valid else None,
            "avg_r2": float(np.mean([r["r2"] for r in valid])) if valid else None,
            "num_samples_total": int(sum(r["num_samples"] for r in per_joint)),
        }

    ranking = sorted(
        [r for r in ranking if r["nrmse"] is not None and r["num_samples"] > 0],
        key=lambda x: x["nrmse"],
        reverse=True,
    )
    return out, ranking[:12]


def _collect_metrics(y_true: list[list[np.ndarray]], y_pred: list[list[np.ndarray]]) -> dict[str, Any]:
    per_joint: list[dict[str, float]] = []
    for j in range(6):
        yt = np.concatenate(y_true[j])
        yp = np.concatenate(y_pred[j])
        per_joint.append(
            {
                "joint_index_1based": j + 1,
                "r2": r2_score(yt, yp),
                "rmse": rmse(yt, yp),
                "nrmse": nrmse(yt, yp),
            }
        )
    return {
        "per_joint": per_joint,
        "avg_r2": float(np.mean([r["r2"] for r in per_joint])),
        "avg_rmse": float(np.mean([r["rmse"] for r in per_joint])),
        "avg_nrmse": float(np.mean([r["nrmse"] for r in per_joint])),
    }


def run_eval(
    raw_dir: Path,
    xml_path: Path,
    snapshot_path: Path,
    preprocess_config_path: Path,
    num_test_files: int = 3,
) -> dict[str, Any]:
    idyn = KR300InverseDynamics(xml_path=xml_path, param_snapshot_path=snapshot_path, residual_enabled=True)
    idyn_phys = KR300InverseDynamics(xml_path=xml_path, param_snapshot_path=snapshot_path, residual_enabled=False)
    preprocess_cfg = load_preprocess_config(preprocess_config_path)
    test_files = _load_test_files(raw_dir, num_test_files=num_test_files)

    y_true_meas = [[] for _ in range(6)]
    y_pred_meas = [[] for _ in range(6)]
    y_pred_meas_phys = [[] for _ in range(6)]
    y_true_ff = [[] for _ in range(6)]
    y_pred_ff = [[] for _ in range(6)]
    y_pred_ff_noref = [[] for _ in range(6)]
    seg_masks_by_file: list[dict[str, np.ndarray]] = []

    for p in test_files:
        m = sio.loadmat(str(p))
        q_deg, qd_deg = _stack_joint_side_measurement(m)
        t = np.ravel(m["time"].astype(float)).astype(float)
        q_rad = np.deg2rad(q_deg)
        qd_rad = np.deg2rad(qd_deg)
        tau_meas_motor = m["tau_meas"].astype(float)

        q_f, qdot_f, qddot_f, tau_meas_f, _ = preprocess_signals(
            q=q_rad,
            qdot=qd_rad,
            tau_meas_motor=tau_meas_motor,
            time_s=t,
            cfg=preprocess_cfg,
        )
        seg_masks_by_file.append(_segment_masks(qdot_f.T, qddot_f.T))

        q = q_f.T
        qdot = qdot_f.T
        qddot = qddot_f.T
        tau_meas_motor = tau_meas_f.T
        tau_ff_motor = m["tau_ref_ff"].astype(float).T

        out = idyn.batch_compute(q, qdot, qddot, output_side="motor")
        tau_pred_meas = out["tau_total_output"]
        tau_pred_meas_phys = idyn_phys.batch_compute(q, qdot, qddot, output_side="motor")["tau_total_output"]

        tau_ff_joint = (
            out["tau_rigid_joint"] + out["tau_reflected_inertia_joint"] + out["tau_hwc_joint"] + out["tau_payload_joint"]
        )
        tau_ff_joint_noref = out["tau_rigid_joint"] + out["tau_hwc_joint"] + out["tau_payload_joint"]
        tau_pred_ff = _motor_map_batch(idyn, tau_ff_joint)
        tau_pred_ff_noref = _motor_map_batch(idyn, tau_ff_joint_noref)

        for j in range(6):
            y_true_meas[j].append(tau_meas_motor[:, j])
            y_pred_meas[j].append(tau_pred_meas[:, j])
            y_pred_meas_phys[j].append(tau_pred_meas_phys[:, j])
            y_true_ff[j].append(tau_ff_motor[:, j])
            y_pred_ff[j].append(tau_pred_ff[:, j])
            y_pred_ff_noref[j].append(tau_pred_ff_noref[:, j])

    segmented, ranking = _collect_segmented_metrics(y_true_meas, y_pred_meas, seg_masks_by_file)
    segmented_phys, ranking_phys = _collect_segmented_metrics(y_true_meas, y_pred_meas_phys, seg_masks_by_file)
    cfg_hash = hashlib.sha256(preprocess_config_path.read_bytes()).hexdigest()
    snapshot_hash = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    split_hash = hashlib.sha256(",".join([p.name for p in test_files]).encode("utf-8")).hexdigest()
    residual_model_hash = (
        hashlib.sha256(idyn.residual_model_path.read_bytes()).hexdigest()
        if getattr(idyn, "residual_model_path", None) is not None and idyn.residual_model_path.exists()
        else None
    )
    return {
        "xml_path": str(xml_path),
        "param_snapshot": str(snapshot_path),
        "preprocess_config_path": str(preprocess_config_path),
        "test_files": [p.name for p in test_files],
        "repro_signature": {
            "preprocess_config_sha256": cfg_hash,
            "param_snapshot_sha256": snapshot_hash,
            "test_files_sha256": split_hash,
            "residual_model_sha256": residual_model_hash,
        },
        "tau_meas_motor_comparison": _collect_metrics(y_true_meas, y_pred_meas),
        "tau_meas_motor_comparison_pure_physics": _collect_metrics(y_true_meas, y_pred_meas_phys),
        "tau_meas_motor_segmented": segmented,
        "tau_meas_failure_segment_ranking": ranking,
        "tau_meas_motor_segmented_pure_physics": segmented_phys,
        "tau_meas_failure_segment_ranking_pure_physics": ranking_phys,
        "tau_ref_ff_motor_comparison_with_reflected": _collect_metrics(y_true_ff, y_pred_ff),
        "tau_ref_ff_motor_comparison_no_reflected": _collect_metrics(y_true_ff, y_pred_ff_noref),
    }


def write_reports(result: dict[str, Any], out_json: Path, out_md: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    meas = result["tau_meas_motor_comparison"]
    meas_phys = result["tau_meas_motor_comparison_pure_physics"]
    ff_r = result["tau_ref_ff_motor_comparison_with_reflected"]
    ff_nr = result["tau_ref_ff_motor_comparison_no_reflected"]
    lines = [
        "# XML 与真机逆动力学数据对比（当前 identified 版）",
        "",
        f"- XML: `{result['xml_path']}`",
        f"- 参数快照: `{result['param_snapshot']}`",
        f"- 预处理配置: `{result['preprocess_config_path']}`",
        f"- 测试文件: `{', '.join(result['test_files'])}`",
        f"- 复现签名: `{result['repro_signature']}`",
        "",
        "## A) 目标 tau_meas（motor）",
        f"- pure physics avg NRMSE: {meas_phys['avg_nrmse']:.6f}",
        f"- physics+residual avg NRMSE: {meas['avg_nrmse']:.6f}",
        f"- avg R2: {meas['avg_r2']:.6f}",
        f"- avg RMSE: {meas['avg_rmse']:.6f}",
        f"- avg NRMSE: {meas['avg_nrmse']:.6f}",
        "",
        "### A.1 分段指标（tau_meas）",
    ]
    for seg in ("static", "low_speed", "dynamic", "transition"):
        segm = result["tau_meas_motor_segmented"][seg]
        lines.append(
            f"- {seg}: avg NRMSE={segm['avg_nrmse']}, avg R2={segm['avg_r2']}, num_samples_total={segm['num_samples_total']}"
        )
    lines += [
        "",
        "### A.2 失败段排名（按 NRMSE）",
    ]
    for r in result["tau_meas_failure_segment_ranking"]:
        lines.append(
            f"- {r['segment']} / J{r['joint_index_1based']}: NRMSE={r['nrmse']:.6f}, samples={r['num_samples']}"
        )
    lines += [
        "",
        "## B) 目标 tau_ref_ff（motor），模型口径 = rigid + reflected + hwc + payload",
        f"- avg R2: {ff_r['avg_r2']:.6f}",
        f"- avg RMSE: {ff_r['avg_rmse']:.6f}",
        f"- avg NRMSE: {ff_r['avg_nrmse']:.6f}",
        "",
        "## C) 目标 tau_ref_ff（motor），模型口径 = rigid + hwc + payload（不含 reflected）",
        f"- avg R2: {ff_nr['avg_r2']:.6f}",
        f"- avg RMSE: {ff_nr['avg_rmse']:.6f}",
        f"- avg NRMSE: {ff_nr['avg_nrmse']:.6f}",
        "",
        f"- 机器可读: `{out_json}`",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = Path("/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data")
    xml_path = root / "kr300_r2500_ultra_identified.xml"
    snapshot = root / "params/identified_params_hwc_friction_focus_noobs.json"
    preprocess_cfg = root / "configs/preprocess_noobs.json"
    result = run_eval(raw_dir, xml_path, snapshot, preprocess_cfg, num_test_files=3)
    out_json = root / "reports/xml_vs_real_inverse_dynamics_noobs.json"
    out_md = root / "reports/xml_vs_real_inverse_dynamics_noobs.md"
    write_reports(result, out_json, out_md)
    print(f"[eval] wrote: {out_md}")
    print(f"[eval] wrote: {out_json}")
    print(f"[eval] tau_meas avg NRMSE={result['tau_meas_motor_comparison']['avg_nrmse']:.6f}")


if __name__ == "__main__":
    main()
