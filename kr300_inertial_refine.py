#!/usr/bin/env python3
"""Refine inertial parameters from inertiafromgeom baseline.

Per-link identified parameters (and ONLY these):
- mass_scale_j: mass scaling for each link
- dcom_j: small CoM shift (xyz) for each link

Inertia rule is fixed:
- principal inertia axes are NOT changed
- principal inertia values are scaled by the same mass_scale_j
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import least_squares

from kr300_data_loader import load_raw_directory
from kr300_drive_train import KR300DriveTrain, default_params as default_drive_params
from kr300_rigid_body_dynamics import KR300RigidBodyDynamics


@dataclass
class LinkBase:
    name: str
    body_id: int
    mass0: float
    com0: np.ndarray
    inertia0: np.ndarray
    iquat0: np.ndarray


def _rmse(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray | None = None) -> float:
    err2 = (y_true - y_pred) ** 2
    if w is None:
        return float(np.sqrt(np.mean(err2)))
    ww = np.clip(np.asarray(w, dtype=float), 1e-12, None)
    return float(np.sqrt(np.sum(ww * err2) / np.sum(ww)))


class Refiner:
    def __init__(self, xml_path: str | Path, link_names: list[str]):
        self.rbd = KR300RigidBodyDynamics(xml_path)
        self.model = self.rbd.model
        self.links: list[LinkBase] = []
        for n in link_names:
            bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n))
            if bid < 0:
                raise ValueError(f"Body not found: {n}")
            self.links.append(
                LinkBase(
                    name=n,
                    body_id=bid,
                    mass0=float(self.model.body_mass[bid]),
                    com0=self.model.body_ipos[bid].copy().astype(float),
                    inertia0=self.model.body_inertia[bid].copy().astype(float),
                    iquat0=self.model.body_iquat[bid].copy().astype(float),
                )
            )

    def apply_theta(self, theta: np.ndarray) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        off = 0
        for l in self.links:
            log_s, dx, dy, dz = theta[off : off + 4]
            s = float(np.exp(log_s))
            com = l.com0 + np.array([dx, dy, dz], dtype=float)
            # Keep principal axes unchanged, only isotropic scale by mass ratio.
            self.model.body_mass[l.body_id] = l.mass0 * s
            self.model.body_inertia[l.body_id] = l.inertia0 * s
            self.model.body_ipos[l.body_id] = com
            out.append(
                {
                    "body_name": l.name,
                    "mass_scale": s,
                    "mass": float(self.model.body_mass[l.body_id]),
                    "inertia_principal": self.model.body_inertia[l.body_id].tolist(),
                    "inertial_quat": l.iquat0.tolist(),
                    "com": com.tolist(),
                }
            )
            off += 4
        return out

    def predict(self, q: np.ndarray, qdot: np.ndarray, qddot: np.ndarray) -> np.ndarray:
        B = q.shape[0]
        y = np.zeros((B, 6), dtype=float)
        for i in range(B):
            y[i] = self.rbd.inverse_dynamics_layer1(q[i], qdot[i], qddot[i])
        return y


def run_fit(config_path: str | Path) -> dict[str, Any]:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    data = load_raw_directory(cfg["raw_data_dir"], unit_mode="rad")

    rng = np.random.default_rng(int(cfg["random_seed"]))
    T = data.q.shape[1]
    n = min(T, int(cfg["sample_size"]))
    idx = np.sort(rng.choice(T, size=n, replace=False))
    q = data.q[:, idx].T
    qdot = data.qdot[:, idx].T
    qddot = data.qddot[:, idx].T
    tau_ff_m = data.tau_ff[:, idx].T

    drive = KR300DriveTrain(default_drive_params())
    tau_target = np.zeros_like(tau_ff_m)
    for i in range(n):
        tau_target[i] = drive.tau_motor_to_joint(tau_ff_m[i])

    ref = Refiner(cfg["xml_path"], cfg["fit_body_names"])

    # weights: static-first
    static_qdot = float(cfg["weights"]["static_abs_qdot_max"])
    static_qdd = float(cfg["weights"]["static_abs_qddot_max"])
    w_static = float(cfg["weights"]["static_weight"])
    w_dyn = float(cfg["weights"]["dynamic_weight"])
    m_static = (np.abs(qdot) <= static_qdot) & (np.abs(qddot) <= static_qdd)
    w = np.where(m_static, w_static, w_dyn)

    nlink = len(cfg["fit_body_names"])
    scale_min = float(cfg["bounds"]["scale_min"])
    scale_max = float(cfg["bounds"]["scale_max"])
    dcom_max = float(cfg["bounds"]["dcom_max"])

    theta0 = np.zeros(4 * nlink, dtype=float)
    lo = np.zeros_like(theta0)
    hi = np.zeros_like(theta0)
    for i in range(nlink):
        lo[4 * i] = np.log(scale_min)
        hi[4 * i] = np.log(scale_max)
        lo[4 * i + 1 : 4 * i + 4] = -dcom_max
        hi[4 * i + 1 : 4 * i + 4] = dcom_max

    pred0 = ref.predict(q, qdot, qddot)
    rmse0 = _rmse(tau_target, pred0)
    wrmse0 = _rmse(tau_target, pred0, w)
    lam = float(cfg.get("prior_lambda", 0.01))

    def residual(theta: np.ndarray) -> np.ndarray:
        ref.apply_theta(theta)
        pred = ref.predict(q, qdot, qddot)
        r_data = ((pred - tau_target) * np.sqrt(w)).reshape(-1)
        r_prior = np.sqrt(lam) * theta
        return np.concatenate([r_data, r_prior], axis=0)

    opt = least_squares(
        residual,
        theta0,
        bounds=(lo, hi),
        max_nfev=int(cfg["optimizer"]["max_nfev"]),
        ftol=float(cfg["optimizer"]["ftol"]),
        xtol=float(cfg["optimizer"]["xtol"]),
        gtol=float(cfg["optimizer"]["gtol"]),
        verbose=int(cfg["optimizer"]["verbose"]),
    )
    links = ref.apply_theta(opt.x)
    pred1 = ref.predict(q, qdot, qddot)
    rmse1 = _rmse(tau_target, pred1)
    wrmse1 = _rmse(tau_target, pred1, w)

    out = {
        "config_path": str(config_path),
        "xml_path": cfg["xml_path"],
        "fit_body_names": cfg["fit_body_names"],
        "identification_mode": "mass_and_com_only_inertia_scaled_by_mass",
        "metrics": {
            "rmse_joint_before_fit": rmse0,
            "rmse_joint_after_fit": rmse1,
            "weighted_rmse_joint_before_fit": wrmse0,
            "weighted_rmse_joint_after_fit": wrmse1,
        },
        "constraints": cfg["bounds"],
        "optimizer": {
            "success": bool(opt.success),
            "status": int(opt.status),
            "message": str(opt.message),
            "nfev": int(opt.nfev),
        },
        "identified_links": links,
    }

    out_json = Path(cfg["outputs"]["identified_json"])
    out_md = Path(cfg["outputs"]["report_md"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    out_md.write_text(
        "\n".join(
            [
                "# 惯性微调辨识报告（inertiafromgeom 基线）",
                "",
                f"- XML: `{cfg['xml_path']}`",
                f"- 每链独立 scale + 小范围 CoM 偏移",
                f"- RMSE: {rmse0:.6f} -> {rmse1:.6f}",
                f"- 加权RMSE: {wrmse0:.6f} -> {wrmse1:.6f}",
                f"- 参数输出：`{out_json}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return out


def main() -> None:
    cfg = Path(__file__).resolve().parent / "configs/fit_inertial_refine.json"
    r = run_fit(cfg)
    print(f"[REFINE] rmse {r['metrics']['rmse_joint_before_fit']:.6f} -> {r['metrics']['rmse_joint_after_fit']:.6f}")


if __name__ == "__main__":
    main()
