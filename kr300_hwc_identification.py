#!/usr/bin/env python3
"""Identify equivalent hydraulic counterbalance (HWC) on J2 from tau_ref_ff.

Model:
  tau_hwc(q2) = h(q2) * alpha / (1 - beta * dl(q2))
with fixed geometry (D, k), where:
  dl(q2) = sqrt(D^2 + k^2 - 2 D k cos(q2)) - (D-k)
  h(q2)  = D k sin(q2) / (D-k + dl(q2))

Conventions:
- q/qdot/qddot are joint-side.
- tau_ref_ff is motor-side and mapped to joint-side before fitting.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from kr300_data_loader import load_raw_directory
from kr300_drive_train import KR300DriveTrain, default_params as default_drive_params
from kr300_rigid_body_dynamics import KR300RigidBodyDynamics


def _dl(q2: np.ndarray, D: float, k: float) -> np.ndarray:
    l = D - k
    return np.sqrt(D * D + k * k - 2.0 * D * k * np.cos(q2)) - l


def _h(q2: np.ndarray, D: float, k: float) -> np.ndarray:
    l = D - k
    dlt = _dl(q2, D, k)
    return (D * k * np.sin(q2)) / (l + dlt)


def _tau_hwc_equiv(q2: np.ndarray, D: float, k: float, alpha: float, beta: float) -> np.ndarray:
    dlt = _dl(q2, D, k)
    denom = 1.0 - beta * dlt
    denom = np.clip(denom, 1e-6, None)
    return _h(q2, D, k) * alpha / denom


def _lowpass_1d(x: np.ndarray, alpha: float) -> np.ndarray:
    """Simple first-order IIR low-pass filter."""
    a = float(np.clip(alpha, 0.0, 1.0))
    y = np.zeros_like(x, dtype=float)
    if x.size == 0:
        return y
    y[0] = x[0]
    for i in range(1, x.size):
        y[i] = (1.0 - a) * y[i - 1] + a * x[i]
    return y


def _select_static_mask(qdot2: np.ndarray, qddot2: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    return (np.abs(qdot2) <= float(cfg["abs_qdot_max"])) & (np.abs(qddot2) <= float(cfg["abs_qddot_max"]))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray | None = None) -> float:
    err2 = (y_true - y_pred) ** 2
    if w is None:
        return float(np.sqrt(np.mean(err2)))
    ww = np.clip(np.asarray(w, dtype=float), 1e-12, None)
    return float(np.sqrt(np.sum(ww * err2) / np.sum(ww)))


def _ratio_stats(tau_hwc: np.ndarray, g_j2: np.ndarray) -> dict[str, float]:
    ratio = np.abs(tau_hwc) / (np.abs(g_j2) + 1e-6)
    return {
        "median_abs_tauhwc_over_abs_gj2": float(np.median(ratio)),
        "p10_abs_tauhwc_over_abs_gj2": float(np.quantile(ratio, 0.10)),
        "p90_abs_tauhwc_over_abs_gj2": float(np.quantile(ratio, 0.90)),
        "max_abs_tauhwc": float(np.max(np.abs(tau_hwc))),
        "max_abs_gj2": float(np.max(np.abs(g_j2))),
    }


def run_fit(config_path: str | Path) -> dict[str, Any]:
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    data = load_raw_directory(cfg["raw_data_dir"], unit_mode="rad")
    q = data.q.T
    qdot = data.qdot.T
    qddot = data.qddot.T
    tau_ff_m = data.tau_ff.T

    drive = KR300DriveTrain(default_drive_params())
    tau_ff_j = np.zeros_like(tau_ff_m)
    for i in range(tau_ff_m.shape[0]):
        tau_ff_j[i] = drive.tau_motor_to_joint(tau_ff_m[i])

    xml_path = cfg["xml_path_for_gravity"]
    rbd = KR300RigidBodyDynamics(xml_path)
    g_j2 = np.zeros(q.shape[0], dtype=float)
    for i in range(q.shape[0]):
        g_j2[i] = rbd.gravity_vector(q[i])[1]

    q2 = q[:, 1]
    qdot2 = qdot[:, 1]
    qddot2 = qddot[:, 1]
    tau_ff_j2 = tau_ff_j[:, 1]
    lp_cfg = cfg.get("preprocess", {})
    if bool(lp_cfg.get("tau_ff_lowpass_enabled", False)):
        tau_ff_j2 = _lowpass_1d(tau_ff_j2, float(lp_cfg.get("tau_ff_lowpass_alpha", 0.08)))
    tau_target = tau_ff_j2 - g_j2

    m_static = _select_static_mask(qdot2, qddot2, cfg["static_selection"])
    abs_g_min = float(cfg["static_selection"].get("abs_g_j2_min", 0.0))
    if abs_g_min > 0.0:
        m_static = m_static & (np.abs(g_j2) >= abs_g_min)
    if int(np.sum(m_static)) < 200:
        raise RuntimeError(f"Too few static samples for HWC fit: {int(np.sum(m_static))}")

    q2_s = q2[m_static]
    g2_s = g_j2[m_static]
    y_s = tau_target[m_static]
    w_s = np.ones_like(y_s)

    D = float(cfg["geometry"]["D"])
    k = float(cfg["geometry"]["k"])
    if not (D > k > 0):
        raise ValueError("Require D > k > 0")

    dlt_s = _dl(q2_s, D, k)
    dlt_max = float(np.max(dlt_s))
    beta_max = float(cfg["bounds"]["beta_max_ratio_to_singularity"]) / max(dlt_max, 1e-6)
    beta_max = max(beta_max, 1e-4)

    alpha0 = float(cfg["initial_guess"]["alpha"])
    beta0 = float(cfg["initial_guess"]["beta"])
    q2_offset0 = float(cfg["initial_guess"].get("q2_offset", 0.0))
    beta0 = float(np.clip(beta0, 1e-6, beta_max * 0.95))
    q2_offset_max = float(cfg["bounds"].get("q2_offset_max_abs", 0.10))
    q2_offset0 = float(np.clip(q2_offset0, -q2_offset_max, q2_offset_max))

    z0 = np.array(
        [
            np.log(max(alpha0, 1e-6)),
            np.log(beta0 / (beta_max - beta0)),
            np.log((q2_offset0 + q2_offset_max) / max(1e-12, (q2_offset_max - q2_offset0))),
        ],
        dtype=float,
    )

    ratio_cfg = cfg["magnitude_constraint"]
    ratio_min = float(ratio_cfg["ratio_min"])
    ratio_max = float(ratio_cfg["ratio_max"])
    ratio_weight = float(ratio_cfg["penalty_weight"])
    prior_lambda = float(cfg.get("prior_lambda", 0.0))

    def decode(z: np.ndarray) -> tuple[float, float, float]:
        alpha = float(np.exp(z[0]))
        s = 1.0 / (1.0 + np.exp(-z[1]))
        beta = float(beta_max * s)
        s_q = 1.0 / (1.0 + np.exp(-z[2]))
        q2_offset = float(-q2_offset_max + 2.0 * q2_offset_max * s_q)
        return alpha, beta, q2_offset

    def residual(z: np.ndarray) -> np.ndarray:
        alpha, beta, q2_offset = decode(z)
        pred = _tau_hwc_equiv(q2_s + q2_offset, D, k, alpha, beta)
        r_data = (pred - y_s) * w_s

        # Enforce HWC magnitude to stay in the same order as gravity on J2.
        abs_pred = np.abs(pred)
        abs_g = np.abs(g2_s) + 1e-6
        r_low = np.maximum(0.0, ratio_min * abs_g - abs_pred)
        r_high = np.maximum(0.0, abs_pred - ratio_max * abs_g)
        r_ratio = ratio_weight * np.concatenate([r_low, r_high], axis=0)

        if prior_lambda > 0:
            r_prior = np.sqrt(prior_lambda) * (z - z0)
            return np.concatenate([r_data, r_ratio, r_prior], axis=0)
        return np.concatenate([r_data, r_ratio], axis=0)

    pred0 = _tau_hwc_equiv(q2_s + q2_offset0, D, k, alpha0, beta0)
    rmse0 = _rmse(y_s, pred0)
    ratio0 = _ratio_stats(pred0, g2_s)

    opt = least_squares(
        residual,
        x0=z0,
        max_nfev=int(cfg["optimizer"]["max_nfev"]),
        ftol=float(cfg["optimizer"]["ftol"]),
        xtol=float(cfg["optimizer"]["xtol"]),
        gtol=float(cfg["optimizer"]["gtol"]),
        verbose=int(cfg["optimizer"]["verbose"]),
    )
    alpha1, beta1, q2_offset1 = decode(opt.x)
    pred1 = _tau_hwc_equiv(q2_s + q2_offset1, D, k, alpha1, beta1)
    rmse1 = _rmse(y_s, pred1)
    ratio1 = _ratio_stats(pred1, g2_s)

    # Optional post-calibration: lock HWC to a minimum same-order gravity ratio.
    post = cfg.get("post_calibration", {})
    post_applied = False
    alpha_scale = 1.0
    if bool(post.get("enabled", False)):
        min_median_ratio = float(post.get("min_median_ratio", 0.8))
        max_alpha_scale = float(post.get("max_alpha_scale", 5.0))
        curr = ratio1["median_abs_tauhwc_over_abs_gj2"]
        if curr < min_median_ratio and curr > 1e-9:
            alpha_scale = float(np.clip(min_median_ratio / curr, 1.0, max_alpha_scale))
            alpha1 = float(alpha1 * alpha_scale)
            pred1 = _tau_hwc_equiv(q2_s + q2_offset1, D, k, alpha1, beta1)
            rmse1 = _rmse(y_s, pred1)
            ratio1 = _ratio_stats(pred1, g2_s)
            post_applied = True

    result = {
        "config_path": str(cfg_path),
        "python_env": cfg["python_env"],
        "raw_data_dir": cfg["raw_data_dir"],
        "xml_path_for_gravity": xml_path,
        "fit_target": "tau_ref_ff_joint_side_j2_minus_g_j2",
        "static_selection": {
            **cfg["static_selection"],
            "num_static_samples": int(np.sum(m_static)),
            "num_total_samples": int(q.shape[0]),
        },
        "geometry": {"D": D, "k": k, "l": D - k},
        "identified_equivalent_params": {
            "alpha": alpha1,
            "beta": beta1,
            "q2_offset": q2_offset1,
            "beta_max_used": beta_max,
        },
        "post_calibration": {
            "enabled": bool(post.get("enabled", False)),
            "applied": post_applied,
            "alpha_scale": alpha_scale,
            "requested_min_median_ratio": float(post.get("min_median_ratio", 0.0)),
        },
        "magnitude_constraint": cfg["magnitude_constraint"],
        "metrics": {
            "rmse_before_fit": rmse0,
            "rmse_after_fit": rmse1,
            "ratio_stats_before": ratio0,
            "ratio_stats_after": ratio1,
        },
        "optimizer": {
            "success": bool(opt.success),
            "status": int(opt.status),
            "message": str(opt.message),
            "nfev": int(opt.nfev),
            "cost": float(opt.cost),
            "optimality": float(opt.optimality),
        },
    }

    out_json = Path(cfg["outputs"]["identified_json"])
    out_md = Path(cfg["outputs"]["report_md"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "# HWC（J2）辨识报告（基于 tau_ref_ff）",
        "",
        f"- 运行环境：conda `{cfg['python_env']}`",
        f"- 配置：`{cfg_path}`",
        f"- 重力模型：`{xml_path}`",
        "",
        "## 目标定义",
        "- `tau_ff_j2 = drivetrain(tau_ref_ff)_j2`",
        "- 拟合目标：`tau_hwc ≈ tau_ff_j2 - g_j2`（静态段）",
        "",
        "## 物理与量级约束",
        f"- 几何固定：D={D:.6f}, k={k:.6f}, l={D-k:.6f}",
        f"- 量级约束比值区间：[{ratio_min:.3f}, {ratio_max:.3f}]（|tau_hwc|/|g_j2|）",
        "",
        "## 指标",
        f"- 静态样本数：{int(np.sum(m_static))}/{q.shape[0]}",
        f"- RMSE 拟合前：{rmse0:.6f}",
        f"- RMSE 拟合后：{rmse1:.6f}",
        f"- ratio(median) 前：{ratio0['median_abs_tauhwc_over_abs_gj2']:.6f}",
        f"- ratio(median) 后：{ratio1['median_abs_tauhwc_over_abs_gj2']:.6f}",
        "",
        "## 辨识结果",
        f"- alpha: {alpha1:.9g}",
        f"- beta: {beta1:.9g}",
        f"- q2_offset(rad): {q2_offset1:.9g}",
        "",
        f"- 结果 JSON：`{out_json}`",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    root = Path(__file__).resolve().parent
    cfg_path = root / "configs/fit_hwc_tau_ff.json"
    result = run_fit(cfg_path)
    print(f"[HWC] wrote result: {cfg_path}")
    print(f"[HWC] rmse_before={result['metrics']['rmse_before_fit']:.6f}")
    print(f"[HWC] rmse_after={result['metrics']['rmse_after_fit']:.6f}")


if __name__ == "__main__":
    main()
