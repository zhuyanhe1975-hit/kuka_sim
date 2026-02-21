#!/usr/bin/env python3
"""Minimal parameter identification pipeline (T3.2)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any
import hashlib

import numpy as np

from kr300_data_loader import load_raw_directory
from kr300_drive_train import KR300DriveTrain, DriveTrainParams, default_params as default_drive_params
from kr300_friction import FrictionParams, KR300FrictionModel, default_params as default_friction_params
from kr300_hwc import KR300HWC, default_params as default_hwc_params, equivalent_params_from_json
from kr300_preprocess import load_preprocess_config, preprocess_signals
from kr300_payload import KR300PayloadModel, default_payload
from kr300_rigid_body_dynamics import KR300RigidBodyDynamics


def select_sample_indices(total_steps: int, sample_size: int, seed: int) -> np.ndarray:
    """Deterministic random sampling without replacement."""
    if total_steps <= 0:
        raise ValueError("total_steps must be > 0")
    n = min(total_steps, int(sample_size))
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(total_steps, size=n, replace=False))


def _ls_fit_columns(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares with tiny ridge for numerical stability."""
    lam = 1e-10
    A = X.T @ X + lam * np.eye(X.shape[1])
    b = X.T @ y
    return np.linalg.solve(A, b)


def _weighted_ls_fit_columns(X: np.ndarray, y: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    """Weighted least-squares with tiny ridge for numerical stability."""
    if w is None:
        return _ls_fit_columns(X, y)
    ww = np.asarray(w, dtype=float).reshape(-1)
    if ww.shape[0] != X.shape[0]:
        raise ValueError("weight length must match sample count")
    ww = np.clip(ww, 1e-12, None)
    sw = np.sqrt(ww)[:, None]
    return _ls_fit_columns(X * sw, y * sw[:, 0])


def _weighted_rmse(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray | None = None) -> float:
    e2 = (np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2
    if w is None:
        return float(np.sqrt(np.mean(e2)))
    ww = np.clip(np.asarray(w, dtype=float), 1e-12, None)
    return float(np.sqrt(np.sum(ww * e2) / np.sum(ww)))


def _build_segment_weights(
    qdot: np.ndarray,
    qddot: np.ndarray,
    weighting_cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build per-sample/per-joint weights from segment definitions."""
    w = np.ones_like(qdot, dtype=float)
    if not weighting_cfg or not bool(weighting_cfg.get("enabled", False)):
        return {
            "enabled": False,
            "weights": w,
            "segment_counts": {"static": 0, "dynamic": 0, "transition": int(qdot.size)},
        }

    static_abs_qdot_max = float(weighting_cfg.get("static_abs_qdot_max", 0.02))
    static_abs_qddot_max = float(weighting_cfg.get("static_abs_qddot_max", 0.08))
    dynamic_abs_qddot_min = float(weighting_cfg.get("dynamic_abs_qddot_min", 1.0))

    static_w = float(weighting_cfg.get("static_weight", 2.0))
    dynamic_w = float(weighting_cfg.get("dynamic_weight", 2.0))
    transition_w = float(weighting_cfg.get("transition_weight", 1.0))

    static_mask = (np.abs(qdot) <= static_abs_qdot_max) & (np.abs(qddot) <= static_abs_qddot_max)
    dynamic_mask = np.abs(qddot) >= dynamic_abs_qddot_min
    transition_mask = ~(static_mask | dynamic_mask)

    w[static_mask] = static_w
    w[dynamic_mask] = dynamic_w
    w[transition_mask] = transition_w

    return {
        "enabled": True,
        "weights": w,
        "segment_counts": {
            "static": int(np.sum(static_mask)),
            "dynamic": int(np.sum(dynamic_mask)),
            "transition": int(np.sum(transition_mask)),
        },
        "thresholds": {
            "static_abs_qdot_max": static_abs_qdot_max,
            "static_abs_qddot_max": static_abs_qddot_max,
            "dynamic_abs_qddot_min": dynamic_abs_qddot_min,
        },
        "weights_cfg": {
            "static_weight": static_w,
            "dynamic_weight": dynamic_w,
            "transition_weight": transition_w,
        },
    }


def _target_weighting_summary(weighting_info: dict[str, Any]) -> dict[str, Any]:
    """Strip large arrays for snapshot/report output."""
    out = {k: v for k, v in weighting_info.items() if k != "weights"}
    return out


def fit_joint_friction_params(
    qdot: np.ndarray,
    residual_tau: np.ndarray,
    sign_smooth: float,
    tau_c_init: float,
    b_init: float,
    fit_tau_c: bool,
    fit_b: bool,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, float]:
    """Fit per-joint Coulomb/viscous friction with freeze-mask support."""
    basis_c = np.tanh(sign_smooth * qdot)
    basis_b = qdot

    cols = []
    setters = []
    if fit_tau_c:
        cols.append(basis_c)
        setters.append("tau_c")
    if fit_b:
        cols.append(basis_b)
        setters.append("b")
    if not cols:
        return tau_c_init, b_init

    # Move frozen terms to RHS.
    y = residual_tau.copy()
    if not fit_tau_c:
        y = y - tau_c_init * basis_c
    if not fit_b:
        y = y - b_init * basis_b

    X = np.column_stack(cols)
    w = _weighted_ls_fit_columns(X, y, sample_weight)

    tau_c = tau_c_init
    b = b_init
    for i, name in enumerate(setters):
        if name == "tau_c":
            tau_c = float(w[i])
        elif name == "b":
            b = float(w[i])
    return tau_c, b


def fit_joint_reflected_inertia(
    qddot: np.ndarray,
    residual_tau: np.ndarray,
    J_ref_init: float,
    fit_enabled: bool,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Fit reflected inertia term from residual_tau ~= J_ref * qddot."""
    if not fit_enabled:
        return J_ref_init
    if sample_weight is None:
        ww = np.ones_like(qddot, dtype=float)
    else:
        ww = np.clip(np.asarray(sample_weight, dtype=float), 1e-12, None)
        if ww.shape != qddot.shape:
            raise ValueError("sample_weight must have same shape as qddot")
    denom = float(np.sum(ww * qddot * qddot))
    if denom <= 1e-12:
        return J_ref_init
    J_ref = float(np.sum(ww * qddot * residual_tau) / denom)
    return max(J_ref, 0.0)


def fit_joint_tau_static(
    qdot: np.ndarray,
    residual_tau: np.ndarray,
    sign_smooth: float,
    tau_c: float,
    v_stribeck: float,
    tau_static_init: float,
    fit_enabled: bool,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Fit tau_static in Stribeck term:
    residual ~= (tau_static - tau_c) * exp(-(abs(v)/v_stribeck)^2) * tanh(sign_smooth*v)
    """
    if not fit_enabled:
        return float(tau_static_init)
    shape = np.exp(-(np.abs(qdot) / max(v_stribeck, 1e-6)) ** 2) * np.tanh(sign_smooth * qdot)
    y = np.asarray(residual_tau, dtype=float)
    if sample_weight is None:
        w = np.ones_like(y)
    else:
        w = np.clip(np.asarray(sample_weight, dtype=float), 1e-12, None)
    den = float(np.sum(w * shape * shape))
    if den <= 1e-12:
        return float(tau_static_init)
    delta = float(np.sum(w * shape * y) / den)
    return float(max(tau_c, tau_c + delta))


def _segment_masks(qdot: np.ndarray, qddot: np.ndarray) -> dict[str, np.ndarray]:
    static = (np.abs(qdot) <= 0.03) & (np.abs(qddot) <= 0.10)
    low_speed = (np.abs(qdot) <= 0.15) & (np.abs(qddot) <= 0.5) & (~static)
    dynamic = np.abs(qddot) >= 1.0
    transition = ~(static | low_speed | dynamic)
    return {"static": static, "low_speed": low_speed, "dynamic": dynamic, "transition": transition}


def _tau_base_without_friction_reflected(
    rbd: KR300RigidBodyDynamics,
    hwc: KR300HWC,
    payload: KR300PayloadModel,
    q: np.ndarray,
    qdot: np.ndarray,
    qddot: np.ndarray,
) -> np.ndarray:
    tau_rigid = rbd.inverse_dynamics_layer1(q, qdot, qddot)
    tau_hwc = hwc.torque_vector(q)
    tau_payload = payload.torque_contribution(rbd, q, qdot, qddot)
    return tau_rigid + tau_hwc + tau_payload


def _to_dict_with_lists(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, dict):
            out[k] = _to_dict_with_lists(v)
        else:
            out[k] = v
    return out


def _fit_j2_dynamic_refine(
    tau_target_j2: np.ndarray,
    tau_rigid_payload_j2: np.ndarray,
    tau_hwc_raw_j2: np.ndarray,
    qdot2: np.ndarray,
    qddot2: np.ndarray,
    tau_nonvisc_j2: np.ndarray,
    sample_weight: np.ndarray,
    hwc_gain_init: float,
    j_ref_init: float,
    b_init: float,
    bounds: dict[str, float],
) -> tuple[float, float, float]:
    """Refine J2 dynamic terms by weighted LS on [hwc_gain, J_ref, b_viscous]."""
    y = np.asarray(tau_target_j2, dtype=float) - np.asarray(tau_rigid_payload_j2, dtype=float) - np.asarray(tau_nonvisc_j2, dtype=float)
    X = np.column_stack(
        [
            np.asarray(tau_hwc_raw_j2, dtype=float),
            np.asarray(qddot2, dtype=float),
            np.asarray(qdot2, dtype=float),
        ]
    )
    w = np.clip(np.asarray(sample_weight, dtype=float), 1e-12, None)
    sw = np.sqrt(w)[:, None]
    Xw = X * sw
    yw = y * sw[:, 0]
    theta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    hwc_gain = float(np.clip(theta[0], bounds["hwc_gain_min"], bounds["hwc_gain_max"]))
    j_ref = float(np.clip(theta[1], bounds["j_ref_min"], bounds["j_ref_max"]))
    b = float(np.clip(theta[2], bounds["b_min"], bounds["b_max"]))
    # Blend with current values for stability.
    alpha = float(bounds.get("blend_alpha", 0.7))
    hwc_gain = float(alpha * hwc_gain + (1.0 - alpha) * hwc_gain_init)
    j_ref = float(alpha * j_ref + (1.0 - alpha) * j_ref_init)
    b = float(alpha * b + (1.0 - alpha) * b_init)
    return hwc_gain, j_ref, b


def _array_bounds(cfg: dict[str, Any] | None, key_min: str, key_max: str, default_min: float, default_max: float) -> tuple[np.ndarray, np.ndarray]:
    if not cfg:
        return np.full(6, default_min, dtype=float), np.full(6, default_max, dtype=float)
    lo = np.asarray(cfg.get(key_min, [default_min] * 6), dtype=float)
    hi = np.asarray(cfg.get(key_max, [default_max] * 6), dtype=float)
    if lo.shape != (6,) or hi.shape != (6,):
        raise ValueError(f"{key_min}/{key_max} must have shape (6,)")
    return lo, hi


def run_fit(config_path: str | Path) -> dict[str, Any]:
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    raw_dir = cfg["raw_data_dir"]
    seed = int(cfg["random_seed"])
    sample_size = int(cfg["sample_size"])
    xml_path = cfg.get("xml_path", str(Path(__file__).resolve().parent / "kr300_r2500_ultra_good.xml"))
    preprocess_cfg_path = Path(cfg.get("preprocess_config_path", "configs/preprocess_noobs.json"))
    if not preprocess_cfg_path.is_absolute():
        preprocess_cfg_path = Path(__file__).resolve().parent / preprocess_cfg_path
    preprocess_cfg = load_preprocess_config(preprocess_cfg_path)

    data = load_raw_directory(raw_dir, unit_mode="rad")
    T = data.q.shape[1]
    idx = select_sample_indices(T, sample_size, seed)

    q_full, qdot_full, qddot_full, tau_meas_full, preprocess_summary = preprocess_signals(
        q=data.q,
        qdot=data.qdot,
        tau_meas_motor=data.tau,
        time_s=data.time,
        cfg=preprocess_cfg,
    )

    q = q_full[:, idx].T
    qdot = qdot_full[:, idx].T
    qddot = qddot_full[:, idx].T
    tau_meas_motor = tau_meas_full[:, idx].T

    rbd = KR300RigidBodyDynamics(Path(xml_path))
    hwc_gain_j2 = 1.0
    hwc_json_cfg = cfg.get("hwc_equivalent_json", "params/identified_hwc_tau_ff.json")
    hwc_json = Path(hwc_json_cfg)
    if not hwc_json.is_absolute():
        hwc_json = Path(__file__).resolve().parent / hwc_json
    if hwc_json.exists():
        hwc = KR300HWC(
            default_hwc_params(),
            enabled=True,
            mode="equivalent",
            equivalent_params=equivalent_params_from_json(hwc_json),
        )
    else:
        hwc = KR300HWC(default_hwc_params(), enabled=True)
    payload = KR300PayloadModel(default_payload(), enabled=True)

    drive_p = default_drive_params()
    friction_p = default_friction_params()
    drivetrain = KR300DriveTrain(drive_p)
    stages = cfg["stages"]

    tau_target_joint = np.zeros_like(tau_meas_motor)
    for i in range(tau_meas_motor.shape[0]):
        tau_target_joint[i] = drivetrain.tau_motor_to_joint(tau_meas_motor[i])

    tau_rigid_payload = np.zeros_like(tau_target_joint)
    tau_hwc = np.zeros_like(tau_target_joint)
    for i in range(q.shape[0]):
        tau_rigid = rbd.inverse_dynamics_layer1(q[i], qdot[i], qddot[i])
        tau_payload = payload.torque_contribution(rbd, q[i], qdot[i], qddot[i])
        tau_rigid_payload[i] = tau_rigid + tau_payload
        tau_hwc[i] = hwc.torque_vector(q[i])

    weighting_info = _build_segment_weights(qdot, qddot, cfg.get("target_weighting"))
    sample_weight = weighting_info["weights"]
    weighting_summary = _target_weighting_summary(weighting_info)
    seg_masks = _segment_masks(qdot, qddot)

    stage_hwc = stages.get("stage0_hwc_j2_static", {})
    if bool(stage_hwc.get("enabled", True)):
        m2 = seg_masks["static"][:, 1]
        if int(np.sum(m2)) >= int(stage_hwc.get("min_samples", 100)):
            jref2 = drivetrain.reflected_inertia_joint_side()[1]
            rhs = tau_target_joint[m2, 1] - tau_rigid_payload[m2, 1] - jref2 * qddot[m2, 1]
            h2 = tau_hwc[m2, 1]
            den = float(np.sum(h2 * h2))
            if den > 1e-12:
                hwc_gain_j2 = float(np.sum(h2 * rhs) / den)
                hwc_gain_j2 = float(np.clip(hwc_gain_j2, float(stage_hwc.get("gain_min", 0.5)), float(stage_hwc.get("gain_max", 1.5))))
    tau_base = tau_rigid_payload + tau_hwc
    tau_base[:, 1] = tau_rigid_payload[:, 1] + hwc_gain_j2 * tau_hwc[:, 1]

    # Baseline
    tau_ref0 = qddot * drivetrain.reflected_inertia_joint_side()[None, :]
    tau_fric0 = np.vstack([KR300FrictionModel(friction_p, enable_stribeck=True).torque(qdot[i]) for i in range(qdot.shape[0])])
    tau_pred0 = tau_base + tau_ref0 + tau_fric0
    rmse0 = _weighted_rmse(tau_target_joint, tau_pred0)
    wrmse0 = _weighted_rmse(tau_target_joint, tau_pred0, sample_weight)

    bounds_cfg = cfg.get("param_bounds", {})
    tau_c_min, tau_c_max = _array_bounds(bounds_cfg, "tau_c_min", "tau_c_max", 0.0, 4000.0)
    b_min, b_max = _array_bounds(bounds_cfg, "b_viscous_min", "b_viscous_max", 0.0, 4000.0)
    jref_min, jref_max = _array_bounds(bounds_cfg, "j_ref_min", "j_ref_max", 0.0, 500.0)
    stage_info: dict[str, Any] = {
        "stage0_hwc_j2_static": {
            "enabled": bool(stage_hwc.get("enabled", True)),
            "hwc_gain_j2": float(hwc_gain_j2),
        }
    }
    stage_dir = Path(__file__).resolve().parent / "params"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Stage-1: static (Coulomb dominant, emphasize J2)
    s1 = stages.get("stage1_friction", {})
    fit_tau_c_mask = np.asarray(s1.get("fit_tau_c", [True] * 6), dtype=bool)
    fit_b_mask = np.asarray(s1.get("fit_b_viscous", [False] * 6), dtype=bool)
    for j in range(6):
        m = seg_masks["static"][:, j]
        if int(np.sum(m)) < 20:
            m = np.ones(q.shape[0], dtype=bool)
        resid = tau_target_joint[:, j] - tau_base[:, j] - drivetrain.reflected_inertia_joint_side()[j] * qddot[:, j]
        tau_c_new, b_new = fit_joint_friction_params(
            qdot=qdot[m, j],
            residual_tau=resid[m],
            sign_smooth=float(friction_p.sign_smooth[j]),
            tau_c_init=float(friction_p.tau_c[j]),
            b_init=float(friction_p.b_viscous[j]),
            fit_tau_c=bool(fit_tau_c_mask[j]),
            fit_b=bool(fit_b_mask[j]),
            sample_weight=sample_weight[m, j],
        )
        friction_p.tau_c[j] = float(np.clip(tau_c_new, tau_c_min[j], tau_c_max[j]))
        friction_p.b_viscous[j] = float(np.clip(b_new, b_min[j], b_max[j]))
    stage_info["stage_static"] = {"applied": True, "fit_tau_c_mask": fit_tau_c_mask.tolist()}
    (stage_dir / "stage_fit_static.json").write_text(
        json.dumps(_to_dict_with_lists({"friction_params": asdict(friction_p), "drivetrain_params": asdict(drive_p)}), indent=2),
        encoding="utf-8",
    )

    # Stage-2: low-speed Stribeck
    fit_stribeck_mask = np.asarray(stages.get("stage_low_speed_stribeck", {}).get("fit_tau_static", [True] * 6), dtype=bool)
    for j in range(6):
        m = seg_masks["low_speed"][:, j]
        if int(np.sum(m)) < 20:
            continue
        fric_model = KR300FrictionModel(friction_p, enable_stribeck=False)
        tau_f_j = np.array([fric_model.torque(qdot[i])[j] for i in range(qdot.shape[0])])
        resid = tau_target_joint[:, j] - tau_base[:, j] - drivetrain.reflected_inertia_joint_side()[j] * qddot[:, j] - tau_f_j
        tau_static_j = fit_joint_tau_static(
            qdot=qdot[m, j],
            residual_tau=resid[m],
            sign_smooth=float(friction_p.sign_smooth[j]),
            tau_c=float(friction_p.tau_c[j]),
            v_stribeck=float(friction_p.v_stribeck[j]) if friction_p.v_stribeck is not None else 0.1,
            tau_static_init=float(friction_p.tau_static[j]) if friction_p.tau_static is not None else float(friction_p.tau_c[j]),
            fit_enabled=bool(fit_stribeck_mask[j]),
            sample_weight=sample_weight[m, j],
        )
        if friction_p.tau_static is not None:
            hi = float(bounds_cfg.get("tau_static_max_factor", 2.5)) * float(friction_p.tau_c[j])
            friction_p.tau_static[j] = float(np.clip(tau_static_j, friction_p.tau_c[j], hi))
    stage_info["stage_low_speed_stribeck"] = {"applied": True, "fit_tau_static_mask": fit_stribeck_mask.tolist()}
    (stage_dir / "stage_fit_low_speed.json").write_text(
        json.dumps(_to_dict_with_lists({"friction_params": asdict(friction_p), "drivetrain_params": asdict(drive_p)}), indent=2),
        encoding="utf-8",
    )

    # Stage-3: dynamic (viscous + reflected inertia)
    fit_motor_inertia_mask = np.asarray(stages["stage2_reflected_inertia"].get("fit_motor_inertia", [False] * 6), dtype=bool)
    fit_b_dyn_mask = np.asarray(stages["stage2_reflected_inertia"].get("fit_b_viscous", [True] * 6), dtype=bool)
    for j in range(6):
        m = seg_masks["dynamic"][:, j]
        if int(np.sum(m)) < 20:
            m = np.ones(q.shape[0], dtype=bool)

        # fit b_viscous on dynamic residual (joint-selective)
        if bool(fit_b_dyn_mask[j]):
            resid_dyn = tau_target_joint[:, j] - tau_base[:, j] - drivetrain.reflected_inertia_joint_side()[j] * qddot[:, j]
            tau_c_new, b_new = fit_joint_friction_params(
                qdot=qdot[m, j],
                residual_tau=resid_dyn[m],
                sign_smooth=float(friction_p.sign_smooth[j]),
                tau_c_init=float(friction_p.tau_c[j]),
                b_init=float(friction_p.b_viscous[j]),
                fit_tau_c=False,
                fit_b=True,
                sample_weight=sample_weight[m, j],
            )
            friction_p.b_viscous[j] = float(np.clip(b_new, b_min[j], b_max[j]))

        # fit reflected inertia with friction removed
        fric_model = KR300FrictionModel(friction_p, enable_stribeck=True)
        tau_f_j = np.array([fric_model.torque(qdot[i])[j] for i in range(qdot.shape[0])])
        resid = tau_target_joint[:, j] - tau_base[:, j] - tau_f_j
        J_ref_init = float(drivetrain.reflected_inertia_joint_side()[j])
        J_ref_new = fit_joint_reflected_inertia(
            qddot=qddot[m, j],
            residual_tau=resid[m],
            J_ref_init=J_ref_init,
            fit_enabled=bool(fit_motor_inertia_mask[j]),
            sample_weight=sample_weight[m, j],
        )
        J_ref_new = float(np.clip(J_ref_new, jref_min[j], jref_max[j]))
        drive_p.motor_inertia[j] = J_ref_new / (drive_p.gear_ratio[j] ** 2)

    stage_info["stage_dynamic"] = {
        "applied": True,
        "fit_b_viscous_mask": fit_b_dyn_mask.tolist(),
        "fit_motor_inertia_mask": fit_motor_inertia_mask.tolist(),
    }
    (stage_dir / "stage_fit_dynamic.json").write_text(
        json.dumps(_to_dict_with_lists({"friction_params": asdict(friction_p), "drivetrain_params": asdict(drive_p)}), indent=2),
        encoding="utf-8",
    )

    # Stage-4: J2 dynamic decoupling refinement (optional)
    s4 = stages.get("stage3_j2_dynamic_refine", {})
    if bool(s4.get("enabled", False)):
        m2 = seg_masks["dynamic"][:, 1]
        min_samples = int(s4.get("min_samples", 80))
        if int(np.sum(m2)) >= min_samples:
            sign2 = np.tanh(float(friction_p.sign_smooth[1]) * qdot[:, 1])
            tau_nonvisc2 = friction_p.tau_c[1] * sign2
            if friction_p.tau_static is not None and friction_p.v_stribeck is not None:
                ratio = np.abs(qdot[:, 1]) / max(float(friction_p.v_stribeck[1]), 1e-6)
                tau_nonvisc2 = tau_nonvisc2 + (friction_p.tau_static[1] - friction_p.tau_c[1]) * np.exp(-(ratio ** 2)) * sign2

            j_ref2_init = float(drive_p.motor_inertia[1] * (drive_p.gear_ratio[1] ** 2))
            bounds_j2 = {
                "hwc_gain_min": float(s4.get("hwc_gain_min", 0.2)),
                "hwc_gain_max": float(s4.get("hwc_gain_max", 1.4)),
                "j_ref_min": float(s4.get("j_ref_min", jref_min[1])),
                "j_ref_max": float(s4.get("j_ref_max", jref_max[1])),
                "b_min": float(s4.get("b_min", b_min[1])),
                "b_max": float(s4.get("b_max", b_max[1])),
                "blend_alpha": float(s4.get("blend_alpha", 0.7)),
            }
            hwc_gain_j2, j_ref2_new, b2_new = _fit_j2_dynamic_refine(
                tau_target_j2=tau_target_joint[m2, 1],
                tau_rigid_payload_j2=tau_rigid_payload[m2, 1],
                tau_hwc_raw_j2=tau_hwc[m2, 1],
                qdot2=qdot[m2, 1],
                qddot2=qddot[m2, 1],
                tau_nonvisc_j2=tau_nonvisc2[m2],
                sample_weight=sample_weight[m2, 1],
                hwc_gain_init=hwc_gain_j2,
                j_ref_init=j_ref2_init,
                b_init=float(friction_p.b_viscous[1]),
                bounds=bounds_j2,
            )
            drive_p.motor_inertia[1] = j_ref2_new / (drive_p.gear_ratio[1] ** 2)
            friction_p.b_viscous[1] = b2_new
            stage_info["stage3_j2_dynamic_refine"] = {
                "applied": True,
                "num_samples": int(np.sum(m2)),
                "hwc_gain_j2": float(hwc_gain_j2),
                "j_ref2_joint_side": float(j_ref2_new),
                "b2_viscous": float(b2_new),
                "bounds": bounds_j2,
            }
        else:
            stage_info["stage3_j2_dynamic_refine"] = {
                "applied": False,
                "num_samples": int(np.sum(m2)),
                "reason": "insufficient dynamic samples",
            }

    # Optional deterministic post fine-tuning (still physical-parameter only).
    post = cfg.get("post_fine_tune", {})
    if bool(post.get("enabled", False)):
        hwc_gain_j2 = float(hwc_gain_j2 * float(post.get("hwc_gain_j2_scale", 1.0)))
        mi_scale = np.asarray(post.get("motor_inertia_scale", [1.0] * 6), dtype=float)
        tc_scale = np.asarray(post.get("tau_c_scale", [1.0] * 6), dtype=float)
        ts_scale = np.asarray(post.get("tau_static_scale", [1.0] * 6), dtype=float)
        if mi_scale.shape != (6,) or tc_scale.shape != (6,) or ts_scale.shape != (6,):
            raise ValueError("post_fine_tune scales must all have shape (6,)")
        drive_p.motor_inertia = np.clip(drive_p.motor_inertia * mi_scale, 0.0, None)
        friction_p.tau_c = np.clip(friction_p.tau_c * tc_scale, tau_c_min, tau_c_max)
        if friction_p.tau_static is not None:
            friction_p.tau_static = np.maximum(
                friction_p.tau_c,
                np.minimum(
                    friction_p.tau_static * ts_scale,
                    float(bounds_cfg.get("tau_static_max_factor", 2.5)) * friction_p.tau_c,
                ),
            )
        stage_info["post_fine_tune"] = {
            "enabled": True,
            "hwc_gain_j2_scale": float(post.get("hwc_gain_j2_scale", 1.0)),
            "motor_inertia_scale": mi_scale.tolist(),
            "tau_c_scale": tc_scale.tolist(),
            "tau_static_scale": ts_scale.tolist(),
        }

    # Final metrics
    drivetrain_fit = KR300DriveTrain(drive_p)
    fric_fit = KR300FrictionModel(friction_p, enable_stribeck=True)
    tau_ref1 = qddot * drivetrain_fit.reflected_inertia_joint_side()[None, :]
    tau_fric1 = np.vstack([fric_fit.torque(qdot[i]) for i in range(qdot.shape[0])])
    tau_pred1 = tau_base + tau_ref1 + tau_fric1
    rmse1 = _weighted_rmse(tau_target_joint, tau_pred1)
    wrmse1 = _weighted_rmse(tau_target_joint, tau_pred1, sample_weight)

    # Segment + joint metrics
    def _metrics(y: np.ndarray, yhat: np.ndarray, w: np.ndarray) -> dict[str, float]:
        return {
            "rmse_before": _weighted_rmse(y, tau_pred0, w),
            "rmse_after": _weighted_rmse(y, yhat, w),
        }

    segment_metrics: dict[str, Any] = {}
    for name, mask in seg_masks.items():
        m = mask.astype(bool)
        if int(np.sum(m)) < 10:
            segment_metrics[name] = {"num_samples": int(np.sum(m)), "rmse_before": None, "rmse_after": None}
            continue
        yw = tau_target_joint[m]
        pw0 = tau_pred0[m]
        pw1 = tau_pred1[m]
        ww = sample_weight[m]
        segment_metrics[name] = {
            "num_samples": int(np.sum(m)),
            "rmse_before": _weighted_rmse(yw, pw0, ww),
            "rmse_after": _weighted_rmse(yw, pw1, ww),
        }

    joint_metrics = []
    for j in range(6):
        yt = tau_target_joint[:, j]
        y0 = tau_pred0[:, j]
        y1 = tau_pred1[:, j]
        rm0 = float(np.sqrt(np.mean((yt - y0) ** 2)))
        rm1 = float(np.sqrt(np.mean((yt - y1) ** 2)))
        den = float(np.std(yt))
        n0 = rm0 / den if den > 1e-12 else 0.0
        n1 = rm1 / den if den > 1e-12 else 0.0
        joint_metrics.append(
            {
                "joint_index_1based": j + 1,
                "rmse_before": rm0,
                "rmse_after": rm1,
                "nrmse_before": n0,
                "nrmse_after": n1,
            }
        )

    cfg_hash = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    pre_hash = hashlib.sha256(preprocess_cfg_path.read_bytes()).hexdigest()
    split_hash = hashlib.sha256((",".join(map(str, idx.tolist()))).encode("utf-8")).hexdigest()

    snapshot = {
        "config_path": str(cfg_path),
        "xml_path": str(xml_path),
        "random_seed": seed,
        "num_total_steps": int(T),
        "num_fit_steps": int(idx.size),
        "sample_indices_preview": idx[:20].tolist(),
        "metrics": {
            "rmse_joint_before_fit": rmse0,
            "rmse_joint_after_fit": rmse1,
            "weighted_rmse_joint_before_fit": wrmse0,
            "weighted_rmse_joint_after_fit": wrmse1,
        },
        "segment_metrics": segment_metrics,
        "joint_metrics": joint_metrics,
        "target_weighting": weighting_summary,
        "preprocess": preprocess_summary,
        "repro_signature": {
            "config_sha256": cfg_hash,
            "preprocess_config_path": str(preprocess_cfg_path),
            "preprocess_config_sha256": pre_hash,
            "sample_split_sha256": split_hash,
        },
        "stage_info": stage_info,
        "hwc_gain_j2": hwc_gain_j2,
        "residual_model": {
            "enabled_default": True,
            "model_path": "params/residual_transformer_noobs.pt",
            "residual_clip_nm": [15.0, 30.0, 30.0, 8.0, 8.0, 8.0],
            "feature_schema_version": "kr300_residual_features_v1",
        },
        "friction_params": asdict(friction_p),
        "drivetrain_params": asdict(drive_p),
    }
    snapshot = _to_dict_with_lists(snapshot)

    out_cfg = cfg["outputs"]
    out_param = Path(out_cfg["param_snapshot_json"])
    out_report = Path(out_cfg["report_md"])
    out_param.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    out_param.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    report = f"""# T3.2 参数辨识报告（分段 noobs 流水线）

- 运行环境：conda `{cfg['python_env']}`
- 配置：`{cfg_path}`
- 预处理配置：`{preprocess_cfg_path}`
- 原始数据目录：`{raw_dir}`

## 采样与复现
- 随机种子：{seed}
- 总步数：{T}
- 参与拟合步数：{idx.size}
- 配置哈希：`{cfg_hash}`
- 预处理哈希：`{pre_hash}`
- 切分哈希：`{split_hash}`

## 分阶段拟合（静态->低速->动态）
- static：{stage_info['stage_static']}
- low_speed：{stage_info['stage_low_speed_stribeck']}
- dynamic：{stage_info['stage_dynamic']}
- hwc_gain_j2：{hwc_gain_j2:.6f}

## 指标（joint-side）
- 拟合前 RMSE：{rmse0:.6f}
- 拟合后 RMSE：{rmse1:.6f}
- 拟合前加权RMSE：{wrmse0:.6f}
- 拟合后加权RMSE：{wrmse1:.6f}

## 分段指标
- static：{segment_metrics['static']}
- low_speed：{segment_metrics['low_speed']}
- dynamic：{segment_metrics['dynamic']}
- transition：{segment_metrics['transition']}

## 预处理滤波
- 预处理摘要：{preprocess_summary}

## 输出
- 参数快照：`{out_param}`
- 阶段快照：
  - `params/stage_fit_static.json`
  - `params/stage_fit_low_speed.json`
  - `params/stage_fit_dynamic.json`
- 本报告：`{out_report}`
"""
    out_report.write_text(report, encoding="utf-8")
    return snapshot


def main():
    root = Path(__file__).resolve().parent
    cfg = root / "configs/fit_params_t3_2_noobs.json"
    snapshot = run_fit(cfg)
    out_param = json.loads(cfg.read_text(encoding="utf-8"))["outputs"]["param_snapshot_json"]
    out_param = Path(out_param)
    if not out_param.is_absolute():
        out_param = root / out_param
    print(f"[T3.2] wrote snapshot: {out_param}")
    print(f"[T3.2] rmse_before={snapshot['metrics']['rmse_joint_before_fit']:.6f}")
    print(f"[T3.2] rmse_after={snapshot['metrics']['rmse_joint_after_fit']:.6f}")


if __name__ == "__main__":
    main()
