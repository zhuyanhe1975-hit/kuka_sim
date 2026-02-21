#!/usr/bin/env python3
"""KR300 benchmark data loader with a stable canonical data contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal

import numpy as np


UnitMode = Literal["deg", "rad"]


@dataclass
class CanonicalData:
    """Canonical KR300 sequence data.

    All array shapes follow (6, T), except `time` with shape (T,).
    """

    q: np.ndarray
    qdot: np.ndarray
    qddot: np.ndarray
    tau: np.ndarray
    tau_ff: np.ndarray
    tau_fb: np.ndarray
    time: np.ndarray
    meta: Dict[str, object]


def deg2rad_array(x: np.ndarray) -> np.ndarray:
    """Convert degree-based arrays to radians."""
    return np.deg2rad(x)


def _stack_measured_joint_side(mat: Dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Use SE for J1-3 and motor sensor for J4-6, matching paper convention."""
    q = np.vstack([mat["q_se_meas"][0:3, :], mat["q_mot_meas"][3:6, :]]).astype(float)
    qdot = np.vstack([mat["qd_se_meas"][0:3, :], mat["qd_mot_meas"][3:6, :]]).astype(float)
    return q, qdot


def _to_qddot(qdot: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Numerically differentiate qdot -> qddot per joint."""
    if time.size < 2:
        return np.zeros_like(qdot)
    dt = float(np.median(np.diff(time)))
    return np.gradient(qdot, dt, axis=1)


def _ensure_required_keys(mat: Dict[str, np.ndarray], keys: List[str], path: Path) -> None:
    missing = [k for k in keys if k not in mat]
    if missing:
        raise KeyError(f"{path.name} missing required keys: {missing}")


def load_raw_recording(path: str | Path, unit_mode: UnitMode = "rad") -> CanonicalData:
    """Load one `recording_*.mat` file into canonical arrays.

    Frame: joint-side generalized coordinates.
    Side: torques are motor-side (as measured), q/qdot/qddot are joint-side.
    """
    try:
        import scipy.io as sio  # Local import: only required for .mat loading.
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "scipy is required to load .mat raw recordings. Install scipy first."
        ) from exc

    p = Path(path)
    mat = sio.loadmat(str(p))
    required = [
        "q_mot_meas",
        "q_se_meas",
        "qd_mot_meas",
        "qd_se_meas",
        "tau_meas",
        "tau_fb_meas",
        "tau_ref_ff",
        "time",
    ]
    _ensure_required_keys(mat, required, p)

    q, qdot = _stack_measured_joint_side(mat)
    time = np.ravel(mat["time"].astype(float))
    qddot = _to_qddot(qdot, time)
    tau = mat["tau_meas"].astype(float)
    tau_fb = mat["tau_fb_meas"].astype(float)
    tau_ff = mat["tau_ref_ff"].astype(float)

    if unit_mode == "rad":
        q = deg2rad_array(q)
        qdot = deg2rad_array(qdot)
        qddot = deg2rad_array(qddot)
    elif unit_mode != "deg":
        raise ValueError(f"Unsupported unit_mode: {unit_mode}")

    dt = float(np.median(np.diff(time))) if time.size > 1 else np.nan
    meta: Dict[str, object] = {
        "source_file": str(p),
        "unit_mode": unit_mode,
        "dt_seconds": dt,
        "measurement_convention": "J1-3 use secondary encoder; J4-6 use motor sensors",
        "torque_side": "motor-side",
        "state_side": "joint-side",
    }
    return CanonicalData(
        q=q,
        qdot=qdot,
        qddot=qddot,
        tau=tau,
        tau_ff=tau_ff,
        tau_fb=tau_fb,
        time=time,
        meta=meta,
    )


def load_raw_directory(raw_dir: str | Path, unit_mode: UnitMode = "rad") -> CanonicalData:
    """Load and concatenate all `recording_*.mat` files from one folder."""
    root = Path(raw_dir)
    files = sorted(root.glob("recording_*.mat"))
    if not files:
        raise FileNotFoundError(f"No recording_*.mat found under: {root}")

    chunks = [load_raw_recording(f, unit_mode=unit_mode) for f in files]

    def cat(attr: str) -> np.ndarray:
        vals = [getattr(c, attr) for c in chunks]
        if attr == "time":
            # Offset each block to keep monotonic combined timeline.
            out: List[np.ndarray] = []
            t_offset = 0.0
            for t in vals:
                t_shift = t - t[0] + t_offset
                out.append(t_shift)
                if t_shift.size > 0:
                    if t_shift.size > 1:
                        dt = float(np.median(np.diff(t_shift)))
                    else:
                        dt = 0.0
                    t_offset = float(t_shift[-1] + dt)
            return np.concatenate(out, axis=0)
        return np.hstack(vals)

    combined = CanonicalData(
        q=cat("q"),
        qdot=cat("qdot"),
        qddot=cat("qddot"),
        tau=cat("tau"),
        tau_ff=cat("tau_ff"),
        tau_fb=cat("tau_fb"),
        time=cat("time"),
        meta={
            "source_dir": str(root),
            "num_files": len(files),
            "file_names": [f.name for f in files],
            "unit_mode": unit_mode,
            "measurement_convention": "J1-3 use secondary encoder; J4-6 use motor sensors",
            "torque_side": "motor-side",
            "state_side": "joint-side",
        },
    )
    return combined
