#!/usr/bin/env python3
"""Shared preprocessing utilities for KR300 noobs pipeline.

Conventions:
- q/qdot/qddot are joint-side, shape (6, T), units rad/rad/s/rad/s^2.
- tau is motor-side, shape (6, T), units Nm.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from scipy.signal import butter, filtfilt


@dataclass
class PreprocessConfig:
    version: str
    enabled: bool
    fs_hz: float
    cutoff_hz: float
    order: int
    filter_q: bool
    filter_qdot: bool
    filter_tau_meas: bool
    qddot_from_filtered_qdot: bool
    outlier_clip_sigma: float
    repair_nan: bool
    min_time_step_s: float


def load_preprocess_config(path: str | Path) -> PreprocessConfig:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    return PreprocessConfig(
        version=str(obj.get("version", "preprocess_noobs_v1")),
        enabled=bool(obj.get("enabled", True)),
        fs_hz=float(obj.get("fs_hz", 10.0)),
        cutoff_hz=float(obj.get("cutoff_hz", 2.0)),
        order=int(obj.get("order", 4)),
        filter_q=bool(obj.get("filter_q", False)),
        filter_qdot=bool(obj.get("filter_qdot", True)),
        filter_tau_meas=bool(obj.get("filter_tau_meas", True)),
        qddot_from_filtered_qdot=bool(obj.get("qddot_from_filtered_qdot", True)),
        outlier_clip_sigma=float(obj.get("outlier_clip_sigma", 6.0)),
        repair_nan=bool(obj.get("repair_nan", True)),
        min_time_step_s=float(obj.get("min_time_step_s", 1e-6)),
    )


def _repair_nan_inf_rows(x: np.ndarray) -> tuple[np.ndarray, int]:
    out = np.asarray(x, dtype=float).copy()
    repaired = 0
    for r in range(out.shape[0]):
        row = out[r]
        bad = ~np.isfinite(row)
        if not np.any(bad):
            continue
        repaired += int(np.sum(bad))
        good_idx = np.where(~bad)[0]
        if good_idx.size == 0:
            out[r] = 0.0
            continue
        out[r, bad] = np.interp(np.where(bad)[0], good_idx, row[good_idx])
    return out, repaired


def _sigma_clip_rows(x: np.ndarray, sigma: float) -> tuple[np.ndarray, int]:
    if sigma <= 0:
        return np.asarray(x, dtype=float).copy(), 0
    out = np.asarray(x, dtype=float).copy()
    clipped = 0
    for r in range(out.shape[0]):
        row = out[r]
        med = float(np.median(row))
        mad = float(np.median(np.abs(row - med)))
        scale = max(1.4826 * mad, 1e-9)
        lo = med - sigma * scale
        hi = med + sigma * scale
        before = row.copy()
        out[r] = np.clip(row, lo, hi)
        clipped += int(np.sum(before != out[r]))
    return out, clipped


def _butter_filtfilt_rows(x: np.ndarray, fs_hz: float, cutoff_hz: float, order: int) -> np.ndarray:
    nyq = 0.5 * fs_hz
    wn = float(cutoff_hz) / max(nyq, 1e-12)
    wn = float(np.clip(wn, 1e-6, 0.999))
    b, a = butter(int(order), wn, btype="low")
    return filtfilt(b, a, x, axis=1)


def _safe_dt(time_s: np.ndarray, fs_hz_default: float, min_step: float) -> float:
    t = np.asarray(time_s, dtype=float).reshape(-1)
    if t.size < 2:
        return 1.0 / max(fs_hz_default, 1e-9)
    dt = float(np.median(np.diff(t)))
    return max(dt, min_step)


def preprocess_signals(
    q: np.ndarray,
    qdot: np.ndarray,
    tau_meas_motor: np.ndarray,
    time_s: np.ndarray,
    cfg: PreprocessConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Preprocess and return q/qdot/qddot/tau with summary."""
    q = np.asarray(q, dtype=float)
    qdot = np.asarray(qdot, dtype=float)
    tau = np.asarray(tau_meas_motor, dtype=float)
    if q.shape != qdot.shape or q.shape != tau.shape or q.ndim != 2 or q.shape[0] != 6:
        raise ValueError("q/qdot/tau must have shape (6,T)")

    summary = {
        "version": cfg.version,
        "enabled": cfg.enabled,
        "fs_hz": cfg.fs_hz,
        "cutoff_hz": cfg.cutoff_hz,
        "order": cfg.order,
        "filter_q": cfg.filter_q,
        "filter_qdot": cfg.filter_qdot,
        "filter_tau_meas": cfg.filter_tau_meas,
        "qddot_from_filtered_qdot": cfg.qddot_from_filtered_qdot,
        "outlier_clip_sigma": cfg.outlier_clip_sigma,
        "repair_nan": cfg.repair_nan,
        "nan_repaired_qdot": 0,
        "nan_repaired_tau": 0,
        "outliers_clipped_qdot": 0,
        "outliers_clipped_tau": 0,
    }

    if cfg.repair_nan:
        qdot, n1 = _repair_nan_inf_rows(qdot)
        tau, n2 = _repair_nan_inf_rows(tau)
        summary["nan_repaired_qdot"] = n1
        summary["nan_repaired_tau"] = n2

    qdot, c1 = _sigma_clip_rows(qdot, cfg.outlier_clip_sigma)
    tau, c2 = _sigma_clip_rows(tau, cfg.outlier_clip_sigma)
    summary["outliers_clipped_qdot"] = c1
    summary["outliers_clipped_tau"] = c2

    if cfg.enabled:
        q_f = _butter_filtfilt_rows(q, cfg.fs_hz, cfg.cutoff_hz, cfg.order) if cfg.filter_q else q.copy()
        qdot_f = _butter_filtfilt_rows(qdot, cfg.fs_hz, cfg.cutoff_hz, cfg.order) if cfg.filter_qdot else qdot.copy()
        tau_f = _butter_filtfilt_rows(tau, cfg.fs_hz, cfg.cutoff_hz, cfg.order) if cfg.filter_tau_meas else tau.copy()
    else:
        q_f = q.copy()
        qdot_f = qdot.copy()
        tau_f = tau.copy()

    dt = _safe_dt(time_s, cfg.fs_hz, cfg.min_time_step_s)
    if cfg.qddot_from_filtered_qdot:
        qddot_f = np.gradient(qdot_f, dt, axis=1)
    else:
        qddot_f = np.gradient(qdot, dt, axis=1)
    summary["dt_seconds_used"] = dt
    return q_f, qdot_f, qddot_f, tau_f, summary

