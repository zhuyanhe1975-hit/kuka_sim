#!/usr/bin/env python3
"""Residual dataset builder for KR300 additive torque correction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio

from kr300_inverse_dynamics import KR300InverseDynamics
from kr300_preprocess import load_preprocess_config, preprocess_signals


SEGMENT_NAMES = ("static", "low_speed", "dynamic", "transition")


@dataclass
class ResidualDataset:
    x_seq: np.ndarray
    y_delta: np.ndarray
    segment_id: np.ndarray
    file_ids: np.ndarray


def _stack_joint_side_measurement(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    q_meas = np.vstack([m["q_se_meas"][0:3, :], m["q_mot_meas"][3:6, :]]).astype(float)
    qd_meas = np.vstack([m["qd_se_meas"][0:3, :], m["qd_mot_meas"][3:6, :]]).astype(float)
    return q_meas, qd_meas


def _segment_id(qdot_last: np.ndarray, qddot_last: np.ndarray) -> int:
    if np.all(np.abs(qdot_last) <= 0.03) and np.all(np.abs(qddot_last) <= 0.10):
        return 0
    if np.all(np.abs(qdot_last) <= 0.15) and np.all(np.abs(qddot_last) <= 0.5):
        return 1
    if np.any(np.abs(qddot_last) >= 1.0):
        return 2
    return 3


def _to_motor(idyn: KR300InverseDynamics, tau_joint_batch: np.ndarray) -> np.ndarray:
    return np.vstack([idyn.drivetrain.tau_joint_to_motor(tau_joint_batch[i]) for i in range(tau_joint_batch.shape[0])])


def _recording_to_windows(
    rec_path: Path,
    idyn: KR300InverseDynamics,
    preprocess_cfg_path: Path,
    window_length: int,
    stride: int,
) -> ResidualDataset:
    m = sio.loadmat(str(rec_path))
    q_deg, qd_deg = _stack_joint_side_measurement(m)
    t = np.ravel(m["time"].astype(float)).astype(float)
    q_rad = np.deg2rad(q_deg)
    qd_rad = np.deg2rad(qd_deg)
    tau_meas = m["tau_meas"].astype(float)
    pp = load_preprocess_config(preprocess_cfg_path)
    q, qdot, qddot, tau_meas, _ = preprocess_signals(q=q_rad, qdot=qd_rad, tau_meas_motor=tau_meas, time_s=t, cfg=pp)

    out = idyn.batch_compute(q.T, qdot.T, qddot.T, output_side="motor")
    tau_rigid_m = _to_motor(idyn, out["tau_rigid_joint"])
    tau_ref_m = _to_motor(idyn, out["tau_reflected_inertia_joint"])
    tau_fric_m = _to_motor(idyn, out["tau_friction_joint"])
    tau_hwc_m = _to_motor(idyn, out["tau_hwc_joint"])
    tau_payload_m = _to_motor(idyn, out["tau_payload_joint"])
    tau_phys_m = out["tau_total_output"]
    delta = tau_meas.T - tau_phys_m

    feat = np.hstack([q.T, qdot.T, qddot.T, tau_rigid_m, tau_ref_m, tau_fric_m, tau_hwc_m, tau_payload_m, tau_phys_m])
    xw = []
    yw = []
    sw = []
    for end in range(window_length - 1, feat.shape[0], stride):
        start = end - window_length + 1
        xw.append(feat[start : end + 1])
        yw.append(delta[end])
        sw.append(_segment_id(qdot[:, end], qddot[:, end]))

    if not xw:
        return ResidualDataset(
            x_seq=np.zeros((0, window_length, feat.shape[1]), dtype=np.float32),
            y_delta=np.zeros((0, 6), dtype=np.float32),
            segment_id=np.zeros((0,), dtype=np.int64),
            file_ids=np.zeros((0,), dtype=np.int64),
        )
    return ResidualDataset(
        x_seq=np.asarray(xw, dtype=np.float32),
        y_delta=np.asarray(yw, dtype=np.float32),
        segment_id=np.asarray(sw, dtype=np.int64),
        file_ids=np.zeros((len(xw),), dtype=np.int64),
    )


def _concat(parts: list[ResidualDataset]) -> ResidualDataset:
    if not parts:
        return ResidualDataset(
            x_seq=np.zeros((0, 1, 1), dtype=np.float32),
            y_delta=np.zeros((0, 6), dtype=np.float32),
            segment_id=np.zeros((0,), dtype=np.int64),
            file_ids=np.zeros((0,), dtype=np.int64),
        )
    return ResidualDataset(
        x_seq=np.concatenate([p.x_seq for p in parts], axis=0),
        y_delta=np.concatenate([p.y_delta for p in parts], axis=0),
        segment_id=np.concatenate([p.segment_id for p in parts], axis=0),
        file_ids=np.concatenate([p.file_ids for p in parts], axis=0),
    )


def build_residual_train_valid(
    raw_dir: str | Path,
    idyn: KR300InverseDynamics,
    preprocess_cfg_path: str | Path,
    window_length: int,
    stride: int,
    valid_ratio: float = 0.1,
    seed: int = 20260221,
    valid_files: list[str] | None = None,
    test_files: list[str] | None = None,
) -> tuple[ResidualDataset, ResidualDataset, dict[str, Any]]:
    """Build train/valid residual windows from raw recordings.

    Test split follows existing policy: tail 3 files excluded from training.
    """
    root = Path(raw_dir)
    files = sorted(root.glob("recording_*.mat"))
    if len(files) < 6:
        raise ValueError("Need at least 6 recordings for train/valid split")
    if test_files is None:
        test_set = {p.name for p in files[-3:]}
    else:
        test_set = set(test_files)
    if valid_files is None:
        pool = [p for p in files if p.name not in test_set]
        valid_set = {p.name for p in pool[-2:]}
    else:
        valid_set = set(valid_files)
    train_files = [p for p in files if p.name not in test_set and p.name not in valid_set]
    valid_file_list = [p for p in files if p.name in valid_set]
    if len(train_files) < 1 or len(valid_file_list) < 1:
        raise ValueError("Invalid train/valid split from provided valid_files/test_files")
    parts: list[ResidualDataset] = []
    for file_id, p in enumerate(train_files):
        ds = _recording_to_windows(
            rec_path=p,
            idyn=idyn,
            preprocess_cfg_path=Path(preprocess_cfg_path),
            window_length=window_length,
            stride=stride,
        )
        ds.file_ids[:] = file_id
        parts.append(ds)
    all_ds = _concat(parts)
    vparts: list[ResidualDataset] = []
    for file_id, p in enumerate(valid_file_list):
        ds = _recording_to_windows(
            rec_path=p,
            idyn=idyn,
            preprocess_cfg_path=Path(preprocess_cfg_path),
            window_length=window_length,
            stride=stride,
        )
        ds.file_ids[:] = file_id
        vparts.append(ds)
    valid = _concat(vparts)
    train = all_ds
    meta = {
        "raw_dir": str(root),
        "num_files_total": len(files),
        "num_files_train": len(train_files),
        "num_files_valid": len(valid_file_list),
        "num_samples_train": int(train.x_seq.shape[0]),
        "num_samples_valid": int(valid.x_seq.shape[0]),
        "feature_dim": int(train.x_seq.shape[2]) if train.x_seq.size else int(valid.x_seq.shape[2]),
        "window_length": int(window_length),
        "stride": int(stride),
        "train_files": [p.name for p in train_files],
        "valid_files": [p.name for p in valid_file_list],
        "test_files": sorted(list(test_set)),
        "segment_names": SEGMENT_NAMES,
    }
    return train, valid, meta
