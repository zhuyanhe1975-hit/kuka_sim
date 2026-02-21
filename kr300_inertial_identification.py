#!/usr/bin/env python3
"""Identify constrained link inertial parameters from tau_ref_ff.

Frame convention:
- Joint coordinates follow KR300 MJCF definition (J1..J6).
Reference frame:
- Joint-side generalized coordinates/torques.
Side convention:
- q/qdot/qddot are joint-side.
- tau_ref_ff from dataset is motor-side and must be mapped to joint-side before fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from kr300_data_loader import load_raw_directory
from kr300_drive_train import KR300DriveTrain, default_params as default_drive_params
from kr300_rigid_body_dynamics import KR300RigidBodyDynamics


def principal_to_abc(I: np.ndarray) -> np.ndarray:
    """Convert principal moments [Ixx, Iyy, Izz] -> [a, b, c], all > 0."""
    I = np.asarray(I, dtype=float)
    if I.shape != (3,):
        raise ValueError(f"I must have shape (3,), got {I.shape}")
    a = 0.5 * (I[1] + I[2] - I[0])
    b = 0.5 * (I[0] + I[2] - I[1])
    c = 0.5 * (I[0] + I[1] - I[2])
    return np.maximum(np.array([a, b, c], dtype=float), 1e-12)


def abc_to_principal(abc: np.ndarray) -> np.ndarray:
    """Convert [a, b, c] -> principal moments [Ixx, Iyy, Izz]."""
    abc = np.asarray(abc, dtype=float)
    if abc.shape != (3,):
        raise ValueError(f"abc must have shape (3,), got {abc.shape}")
    a, b, c = abc
    return np.array([b + c, a + c, a + b], dtype=float)


def select_sample_indices(total_steps: int, sample_size: int, seed: int) -> np.ndarray:
    if total_steps <= 0:
        raise ValueError("total_steps must be > 0")
    n = min(total_steps, int(sample_size))
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(total_steps, size=n, replace=False))


def _segment_weights(
    qdot: np.ndarray,
    qddot: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    w = np.ones_like(qdot, dtype=float)
    if not bool(cfg.get("enabled", True)):
        return w, {"enabled": False}
    static_abs_qdot_max = float(cfg.get("static_abs_qdot_max", 0.03))
    static_abs_qddot_max = float(cfg.get("static_abs_qddot_max", 0.10))
    dynamic_abs_qddot_min = float(cfg.get("dynamic_abs_qddot_min", 1.00))
    w_static = float(cfg.get("static_weight", 2.0))
    w_dynamic = float(cfg.get("dynamic_weight", 2.0))
    w_transition = float(cfg.get("transition_weight", 1.0))
    static_mask = (np.abs(qdot) <= static_abs_qdot_max) & (np.abs(qddot) <= static_abs_qddot_max)
    dynamic_mask = np.abs(qddot) >= dynamic_abs_qddot_min
    transition_mask = ~(static_mask | dynamic_mask)
    w[static_mask] = w_static
    w[dynamic_mask] = w_dynamic
    w[transition_mask] = w_transition
    summary = {
        "enabled": True,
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
        "weights": {
            "static_weight": w_static,
            "dynamic_weight": w_dynamic,
            "transition_weight": w_transition,
        },
    }
    return w, summary


@dataclass
class BodyInit:
    name: str
    body_id: int
    mass0: float
    com0: np.ndarray
    abc0: np.ndarray


class ConstrainedInertialFitter:
    """Fit constrained inertial parameters on top of the current MJCF kinematics."""

    def __init__(self, xml_path: str | Path, fit_body_names: list[str]):
        self.rbd = KR300RigidBodyDynamics(xml_path)
        self.model = self.rbd.model
        self.data = self.rbd.data
        self.bodies: list[BodyInit] = []
        for name in fit_body_names:
            bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))
            if bid < 0:
                raise ValueError(f"Body not found in MJCF: {name}")
            mass0 = float(self.model.body_mass[bid])
            com0 = self.model.body_ipos[bid].copy().astype(float)
            I0 = self.model.body_inertia[bid].copy().astype(float)
            abc0 = principal_to_abc(I0)
            self.bodies.append(BodyInit(name=name, body_id=bid, mass0=mass0, com0=com0, abc0=abc0))

    def make_theta0(self) -> np.ndarray:
        vals: list[float] = []
        for b in self.bodies:
            vals.extend(
                [
                    float(np.log(max(b.mass0, 1e-12))),
                    0.0,
                    0.0,
                    0.0,
                    float(np.log(max(b.abc0[0], 1e-12))),
                    float(np.log(max(b.abc0[1], 1e-12))),
                    float(np.log(max(b.abc0[2], 1e-12))),
                ]
            )
        return np.asarray(vals, dtype=float)

    def make_bounds(
        self,
        mass_ratio_min: float,
        mass_ratio_max: float,
        com_delta_max: float,
        inertia_ratio_min: float,
        inertia_ratio_max: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        lo: list[float] = []
        hi: list[float] = []
        for b in self.bodies:
            lo.extend(
                [
                    float(np.log(max(b.mass0 * mass_ratio_min, 1e-12))),
                    -com_delta_max,
                    -com_delta_max,
                    -com_delta_max,
                    float(np.log(max(b.abc0[0] * inertia_ratio_min, 1e-12))),
                    float(np.log(max(b.abc0[1] * inertia_ratio_min, 1e-12))),
                    float(np.log(max(b.abc0[2] * inertia_ratio_min, 1e-12))),
                ]
            )
            hi.extend(
                [
                    float(np.log(max(b.mass0 * mass_ratio_max, 1e-12))),
                    com_delta_max,
                    com_delta_max,
                    com_delta_max,
                    float(np.log(max(b.abc0[0] * inertia_ratio_max, 1e-12))),
                    float(np.log(max(b.abc0[1] * inertia_ratio_max, 1e-12))),
                    float(np.log(max(b.abc0[2] * inertia_ratio_max, 1e-12))),
                ]
            )
        return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)

    def apply_theta(self, theta: np.ndarray) -> list[dict[str, Any]]:
        theta = np.asarray(theta, dtype=float)
        expected = 7 * len(self.bodies)
        if theta.shape != (expected,):
            raise ValueError(f"theta shape mismatch, expected {(expected,)}, got {theta.shape}")
        decoded: list[dict[str, Any]] = []
        off = 0
        for b in self.bodies:
            logm, dx, dy, dz, loga, logb, logc = theta[off : off + 7]
            mass = float(np.exp(logm))
            com = b.com0 + np.array([dx, dy, dz], dtype=float)
            abc = np.exp(np.array([loga, logb, logc], dtype=float))
            inertia = abc_to_principal(abc)
            self.model.body_mass[b.body_id] = mass
            self.model.body_ipos[b.body_id] = com
            self.model.body_inertia[b.body_id] = inertia
            decoded.append(
                {
                    "body_name": b.name,
                    "mass": mass,
                    "com": com.tolist(),
                    "inertia_principal": inertia.tolist(),
                }
            )
            off += 7
        return decoded

    def predict_tau_layer1(self, q: np.ndarray, qdot: np.ndarray, qddot: np.ndarray) -> np.ndarray:
        B = q.shape[0]
        out = np.zeros((B, 6), dtype=float)
        for i in range(B):
            out[i] = self.rbd.inverse_dynamics_layer1(q[i], qdot[i], qddot[i])
        return out


def _rmse(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray | None = None) -> float:
    err2 = (y_true - y_pred) ** 2
    if w is None:
        return float(np.sqrt(np.mean(err2)))
    ww = np.clip(w, 1e-12, None)
    return float(np.sqrt(np.sum(ww * err2) / np.sum(ww)))


def run_fit(config_path: str | Path) -> dict[str, Any]:
    try:
        from scipy.optimize import least_squares
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("scipy is required for inertial parameter fitting") from exc

    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    data = load_raw_directory(cfg["raw_data_dir"], unit_mode="rad")
    idx = select_sample_indices(data.q.shape[1], int(cfg["sample_size"]), int(cfg["random_seed"]))
    q = data.q[:, idx].T
    qdot = data.qdot[:, idx].T
    qddot = data.qddot[:, idx].T
    tau_ff_m = data.tau_ff[:, idx].T

    drive = KR300DriveTrain(default_drive_params())
    tau_target = np.zeros_like(tau_ff_m)
    for i in range(tau_ff_m.shape[0]):
        tau_target[i] = drive.tau_motor_to_joint(tau_ff_m[i])

    weights, weight_summary = _segment_weights(qdot, qddot, cfg.get("target_weighting", {}))

    fitter = ConstrainedInertialFitter(cfg["xml_path"], cfg["fit_body_names"])
    theta0 = fitter.make_theta0()
    lo, hi = fitter.make_bounds(
        mass_ratio_min=float(cfg["bounds"]["mass_ratio_min"]),
        mass_ratio_max=float(cfg["bounds"]["mass_ratio_max"]),
        com_delta_max=float(cfg["bounds"]["com_delta_max"]),
        inertia_ratio_min=float(cfg["bounds"]["inertia_ratio_min"]),
        inertia_ratio_max=float(cfg["bounds"]["inertia_ratio_max"]),
    )

    prior_lambda = float(cfg.get("prior_lambda", 0.01))
    sqrt_w = np.sqrt(weights)

    pred0 = fitter.predict_tau_layer1(q, qdot, qddot)
    rmse0 = _rmse(tau_target, pred0)
    wrmse0 = _rmse(tau_target, pred0, weights)

    def residual(theta: np.ndarray) -> np.ndarray:
        fitter.apply_theta(theta)
        pred = fitter.predict_tau_layer1(q, qdot, qddot)
        r_data = ((pred - tau_target) * sqrt_w).reshape(-1)
        if prior_lambda <= 0:
            return r_data
        r_prior = np.sqrt(prior_lambda) * (theta - theta0)
        return np.concatenate([r_data, r_prior], axis=0)

    res = least_squares(
        residual,
        x0=theta0,
        bounds=(lo, hi),
        max_nfev=int(cfg.get("max_nfev", 40)),
        verbose=int(cfg.get("verbose", 1)),
        ftol=float(cfg.get("ftol", 1e-6)),
        xtol=float(cfg.get("xtol", 1e-6)),
        gtol=float(cfg.get("gtol", 1e-6)),
    )

    bodies_fit = fitter.apply_theta(res.x)
    pred1 = fitter.predict_tau_layer1(q, qdot, qddot)
    rmse1 = _rmse(tau_target, pred1)
    wrmse1 = _rmse(tau_target, pred1, weights)

    out = {
        "config_path": str(cfg_path),
        "python_env": cfg["python_env"],
        "raw_data_dir": cfg["raw_data_dir"],
        "xml_path": cfg["xml_path"],
        "fit_body_names": cfg["fit_body_names"],
        "random_seed": int(cfg["random_seed"]),
        "sample_size": int(idx.size),
        "sample_indices_preview": idx[:20].tolist(),
        "target_signal": "tau_ref_ff (motor-side) -> mapped to joint-side via drivetrain",
        "metrics": {
            "rmse_joint_before_fit": rmse0,
            "rmse_joint_after_fit": rmse1,
            "weighted_rmse_joint_before_fit": wrmse0,
            "weighted_rmse_joint_after_fit": wrmse1,
        },
        "target_weighting": weight_summary,
        "constraints": {
            "mass_positive": True,
            "inertia_positive_definite_via_principal_paramization": True,
            "bounds": cfg["bounds"],
        },
        "optimizer": {
            "success": bool(res.success),
            "status": int(res.status),
            "message": str(res.message),
            "nfev": int(res.nfev),
            "cost": float(res.cost),
            "optimality": float(res.optimality),
        },
        "identified_bodies": bodies_fit,
    }

    out_json = Path(cfg["outputs"]["identified_json"])
    out_md = Path(cfg["outputs"]["report_md"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [
        "# tau_ref_ff 约束惯性参数辨识报告",
        "",
        f"- 运行环境：conda `{cfg['python_env']}`",
        f"- 配置：`{cfg_path}`",
        f"- MJCF：`{cfg['xml_path']}`",
        f"- 拟合体：{cfg['fit_body_names']}",
        f"- 目标：`tau_ref_ff`（motor-side）映射到 joint-side 后拟合 Layer1 逆动力学",
        "",
        "## 约束",
        "- 质量：`mass > 0`（log 参数化）",
        "- 主惯量：通过 `abc -> (Ixx,Iyy,Izz)` 参数化确保正值与三角不等式可实现",
        f"- 边界：{cfg['bounds']}",
        "",
        "## 指标（joint-side）",
        f"- RMSE 拟合前：{rmse0:.6f}",
        f"- RMSE 拟合后：{rmse1:.6f}",
        f"- 加权RMSE 拟合前：{wrmse0:.6f}",
        f"- 加权RMSE 拟合后：{wrmse1:.6f}",
        "",
        "## 优化器",
        f"- success: {res.success}",
        f"- status: {res.status}",
        f"- message: {res.message}",
        f"- nfev: {res.nfev}",
        "",
        f"- 参数输出：`{out_json}`",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> None:
    root = Path(__file__).resolve().parent
    cfg_path = root / "configs/fit_inertial_tau_ff.json"
    result = run_fit(cfg_path)
    print("[InertialFit] wrote:", cfg_path)
    print(f"[InertialFit] rmse_before={result['metrics']['rmse_joint_before_fit']:.6f}")
    print(f"[InertialFit] rmse_after={result['metrics']['rmse_joint_after_fit']:.6f}")


if __name__ == "__main__":
    main()

