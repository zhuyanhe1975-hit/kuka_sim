#!/usr/bin/env python3
"""Identify equivalent per-joint feedback gains from raw KUKA benchmark data.

Model:
  tau_fb ~= P * (q_ref - q_meas) + D * (qd_ref - qd_meas) [+ I * int(e_pos) ] + bias

All fits are done per-joint with optional lag search in samples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy.io as sio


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


def build_data(raw_dir: Path):
    files = sorted(raw_dir.glob("recording_*.mat"))
    if not files:
        raise FileNotFoundError(f"No recording_*.mat files found in {raw_dir}")

    q_ref_all: List[np.ndarray] = []
    q_meas_all: List[np.ndarray] = []
    qd_ref_all: List[np.ndarray] = []
    qd_meas_all: List[np.ndarray] = []
    tau_fb_all: List[np.ndarray] = []
    dt_list: List[float] = []

    for f in files:
        m = sio.loadmat(str(f))
        if "recording_ok" not in m:
            continue

        # Dataset convention: use secondary encoder for main axes 1-3,
        # and motor-side signals for hand axes 4-6.
        q_meas = np.vstack([m["q_se_meas"][0:3, :], m["q_mot_meas"][3:6, :]]).astype(float)
        qd_meas = np.vstack([m["qd_se_meas"][0:3, :], m["qd_mot_meas"][3:6, :]]).astype(float)
        q_ref = m["q_ref"].astype(float)
        qd_ref = m["qd_ref"].astype(float)
        tau_fb = m["tau_fb_meas"].astype(float)
        t = np.ravel(m["time"].astype(float))
        if t.size > 1:
            dt_list.append(float(np.median(np.diff(t))))

        q_ref_all.append(q_ref)
        q_meas_all.append(q_meas)
        qd_ref_all.append(qd_ref)
        qd_meas_all.append(qd_meas)
        tau_fb_all.append(tau_fb)

    q_ref_cat = np.hstack(q_ref_all)
    q_meas_cat = np.hstack(q_meas_all)
    qd_ref_cat = np.hstack(qd_ref_all)
    qd_meas_cat = np.hstack(qd_meas_all)
    tau_fb_cat = np.hstack(tau_fb_all)
    dt = float(np.median(dt_list)) if dt_list else 0.004
    return q_ref_cat, q_meas_cat, qd_ref_cat, qd_meas_cat, tau_fb_cat, dt, files


def fit_joint(
    e_pos: np.ndarray,
    e_vel: np.ndarray,
    tau: np.ndarray,
    dt: float,
    max_lag: int,
    fit_i: bool,
) -> Dict:
    best = None
    for lag in range(max_lag + 1):
        if lag > 0:
            x_ep = e_pos[:-lag]
            x_ev = e_vel[:-lag]
            y = tau[lag:]
        else:
            x_ep = e_pos
            x_ev = e_vel
            y = tau

        mask = np.isfinite(x_ep) & np.isfinite(x_ev) & np.isfinite(y)
        x_ep = x_ep[mask]
        x_ev = x_ev[mask]
        y = y[mask]
        if x_ep.size < 1000:
            continue

        cols = [x_ep, x_ev]
        if fit_i:
            # Equivalent integral state on aligned sequence.
            i_state = np.cumsum(x_ep) * dt
            cols.append(i_state)
        cols.append(np.ones_like(x_ep))  # bias
        X = np.column_stack(cols)

        # Small ridge for numerical stability.
        lam = 1e-6
        A = X.T @ X + lam * np.eye(X.shape[1])
        b = X.T @ y
        w = np.linalg.solve(A, b)
        y_hat = X @ w
        score = r2_score(y, y_hat)
        err = nrmse(y, y_hat)

        rec = {
            "lag_samples": lag,
            "lag_seconds": lag * dt,
            "weights": w,
            "r2": score,
            "nrmse": err,
            "num_samples": int(y.size),
        }
        if best is None or rec["r2"] > best["r2"]:
            best = rec

    if best is None:
        raise RuntimeError("No valid fit found")
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-dir",
        default="/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data",
    )
    parser.add_argument(
        "--out-json",
        default="/home/yhzhu/Industrial Robot/kuka/identified_pid_from_raw.json",
    )
    parser.add_argument("--max-lag", type=int, default=3, help="Lag search in samples (4ms/sample)")
    parser.add_argument("--no-i", action="store_true", help="Fit PD+bias only")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_json = Path(args.out_json)

    print(f"[identify_pid_from_raw][START] raw_dir={raw_dir}, out_json={out_json}, fit_i={not args.no_i}, max_lag={args.max_lag}")

    q_ref, q_meas, qd_ref, qd_meas, tau_fb, dt, files = build_data(raw_dir)
    e_pos = q_ref - q_meas
    e_vel = qd_ref - qd_meas

    fit_i = not args.no_i
    joint_results = []
    deg_to_rad_gain = 180.0 / np.pi

    for j in range(6):
        best = fit_joint(e_pos[j], e_vel[j], tau_fb[j], dt, args.max_lag, fit_i)
        w = best["weights"]
        if fit_i:
            kp_deg, kd_deg, ki_deg, bias = map(float, w)
        else:
            kp_deg, kd_deg, bias = map(float, w)
            ki_deg = 0.0

        rec = {
            "joint_index_1based": j + 1,
            "best_lag_samples": int(best["lag_samples"]),
            "best_lag_seconds": float(best["lag_seconds"]),
            "r2": float(best["r2"]),
            "nrmse": float(best["nrmse"]),
            "kp_Nm_per_deg": kp_deg,
            "kd_Nm_per_deg_per_s": kd_deg,
            "ki_Nm_per_deg_s": ki_deg,
            "bias_Nm": float(bias),
            "kp_Nm_per_rad": kp_deg * deg_to_rad_gain,
            "kd_Nm_per_rad_per_s": kd_deg * deg_to_rad_gain,
            "ki_Nm_per_rad_s": ki_deg * deg_to_rad_gain,
            "num_samples": int(best["num_samples"]),
        }
        joint_results.append(rec)

    summary = {
        "source_raw_dir": str(raw_dir),
        "num_files": len(files),
        "file_names": [f.name for f in files],
        "dt_seconds": dt,
        "fit_model": "tau_fb = P*e_pos + D*e_vel + I*int(e_pos) + bias" if fit_i else "tau_fb = P*e_pos + D*e_vel + bias",
        "lag_search_samples": [0, args.max_lag],
        "joint_results": joint_results,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote: {out_json}")
    for rec in joint_results:
        print(
            f"J{rec['joint_index_1based']}: "
            f"lag={rec['best_lag_samples']} ({rec['best_lag_seconds']:.4f}s), "
            f"R2={rec['r2']:.4f}, NRMSE={rec['nrmse']:.4f}, "
            f"Kp(rad)={rec['kp_Nm_per_rad']:.2f}, Kd(rad/s)={rec['kd_Nm_per_rad_per_s']:.2f}, Ki(rad)={rec['ki_Nm_per_rad_s']:.2f}"
        )


if __name__ == "__main__":
    main()

