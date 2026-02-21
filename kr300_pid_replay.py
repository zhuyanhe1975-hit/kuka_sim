#!/usr/bin/env python3
"""PD/PID feedback torque replay utilities for KR300 raw dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio


@dataclass
class JointPID:
    kp: float
    kd: float
    ki: float
    bias: float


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


def load_pid_params(path: str | Path) -> list[JointPID]:
    """Load per-joint gains from identified_*_from_raw.json."""
    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    out: list[JointPID] = []
    for jr in obj["joint_results"]:
        out.append(
            JointPID(
                kp=float(jr["kp_Nm_per_rad"]),
                kd=float(jr["kd_Nm_per_rad_per_s"]),
                ki=float(jr.get("ki_Nm_per_rad_s", 0.0)),
                bias=float(jr.get("bias_Nm", 0.0)),
            )
        )
    if len(out) != 6:
        raise ValueError(f"Expected 6 joint params, got {len(out)}")
    return out


def _stack_measured_joint_side(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    q_meas = np.vstack([m["q_se_meas"][0:3, :], m["q_mot_meas"][3:6, :]]).astype(float)
    qd_meas = np.vstack([m["qd_se_meas"][0:3, :], m["qd_mot_meas"][3:6, :]]).astype(float)
    return q_meas, qd_meas


def _to_rad(x_deg: np.ndarray) -> np.ndarray:
    return np.deg2rad(x_deg)


def replay_feedback_tau(
    q_ref_rad: np.ndarray,
    q_meas_rad: np.ndarray,
    qd_ref_rad: np.ndarray,
    qd_meas_rad: np.ndarray,
    dt: float,
    pid: list[JointPID],
) -> np.ndarray:
    """Replay tau_fb = Kp*e + Kd*edot + Ki*int(e) + bias, output shape (6,T)."""
    if q_ref_rad.shape != q_meas_rad.shape or q_ref_rad.shape != qd_ref_rad.shape or q_ref_rad.shape != qd_meas_rad.shape:
        raise ValueError("All input arrays must share shape (6,T)")
    if q_ref_rad.shape[0] != 6:
        raise ValueError("Expected joint dimension 6")
    T = q_ref_rad.shape[1]
    out = np.zeros((6, T), dtype=float)
    e = q_ref_rad - q_meas_rad
    edot = qd_ref_rad - qd_meas_rad
    eint = np.cumsum(e, axis=1) * float(dt)
    for j in range(6):
        pj = pid[j]
        out[j] = pj.kp * e[j] + pj.kd * edot[j] + pj.ki * eint[j] + pj.bias
    return out


def evaluate_on_recording(mat_path: str | Path, pid: list[JointPID]) -> dict[str, Any]:
    m = sio.loadmat(str(mat_path))
    q_meas_deg, qd_meas_deg = _stack_measured_joint_side(m)
    q_ref_deg = m["q_ref"].astype(float)
    qd_ref_deg = m["qd_ref"].astype(float)
    tau_fb_meas = m["tau_fb_meas"].astype(float)
    tau_fb_from_tau = m["tau_meas"].astype(float) - m["tau_ref_ff"].astype(float)
    t = np.ravel(m["time"].astype(float))
    dt = float(np.median(np.diff(t))) if t.size > 1 else 0.004

    q_ref = _to_rad(q_ref_deg)
    q_meas = _to_rad(q_meas_deg)
    qd_ref = _to_rad(qd_ref_deg)
    qd_meas = _to_rad(qd_meas_deg)

    tau_fb_pred = replay_feedback_tau(q_ref, q_meas, qd_ref, qd_meas, dt=dt, pid=pid)

    per_joint = []
    for j in range(6):
        y = tau_fb_meas[j]
        yhat = tau_fb_pred[j]
        per_joint.append(
            {
                "joint_index_1based": j + 1,
                "r2": r2_score(y, yhat),
                "nrmse": nrmse(y, yhat),
            }
        )

    fb_path_consistency = float(np.max(np.abs(tau_fb_meas - tau_fb_from_tau)))
    return {
        "file": Path(mat_path).name,
        "dt_seconds": dt,
        "per_joint": per_joint,
        "avg_r2": float(np.mean([x["r2"] for x in per_joint])),
        "avg_nrmse": float(np.mean([x["nrmse"] for x in per_joint])),
        "tau_fb_path_consistency_max_abs": fb_path_consistency,
    }

