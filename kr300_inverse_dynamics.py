#!/usr/bin/env python3
"""Unified inverse dynamics aggregator for KR300 (Engineering 1.0)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import json
import warnings

import numpy as np

from kr300_drive_train import KR300DriveTrain, default_params as default_drive_params
from kr300_friction import KR300FrictionModel, FrictionParams, default_params as default_friction_params
from kr300_hwc import KR300HWC, default_params as default_hwc_params, equivalent_params_from_json
from kr300_payload import KR300PayloadModel, default_payload
from kr300_residual_infer import KR300ResidualInfer
from kr300_rigid_body_dynamics import KR300RigidBodyDynamics


OutputSide = Literal["joint", "motor"]


@dataclass
class InverseDynamicsResult:
    """Decomposed inverse dynamics result."""

    output_side: OutputSide
    tau_rigid_joint: np.ndarray
    tau_reflected_inertia_joint: np.ndarray
    tau_friction_joint: np.ndarray
    tau_hwc_joint: np.ndarray
    tau_payload_joint: np.ndarray
    tau_residual_motor: np.ndarray
    tau_total_joint: np.ndarray
    tau_total_output: np.ndarray


class KR300InverseDynamics:
    """KR300 inverse dynamics aggregator with explicit layer decomposition.

    Inputs:
    - q_j, qdot_j, qddot_j in joint-space, units rad / rad/s / rad/s^2, shape (6,)

    Output:
    - `tau_total_output` in requested `output_side`:
      - `joint`: joint-side torque (Nm)
      - `motor`: motor-side torque (Nm), via explicit drivetrain mapping
    """

    def __init__(
        self,
        xml_path: str | Path | None = None,
        param_snapshot_path: str | Path | None = None,
        residual_enabled: bool = True,
        residual_model_path: str | Path | None = None,
        residual_clip_nm: np.ndarray | None = None,
        drivetrain: KR300DriveTrain | None = None,
        friction: KR300FrictionModel | None = None,
        hwc: KR300HWC | None = None,
        payload: KR300PayloadModel | None = None,
    ):
        xml = Path(xml_path) if xml_path is not None else (Path(__file__).resolve().parent / "kr300_r2500_ultra_good.xml")
        self.rbd = KR300RigidBodyDynamics(xml)
        if drivetrain is not None:
            self.drivetrain = drivetrain
        else:
            self.drivetrain = KR300DriveTrain(default_drive_params())
        if friction is not None:
            self.friction = friction
        else:
            self.friction = KR300FrictionModel(default_friction_params(), enable_stribeck=False)
        if hwc is not None:
            self.hwc = hwc
        else:
            hwc_json = Path(__file__).resolve().parent / "params/identified_hwc_tau_ff.json"
            if hwc_json.exists():
                self.hwc = KR300HWC(
                    default_hwc_params(),
                    enabled=True,
                    mode="equivalent",
                    equivalent_params=equivalent_params_from_json(hwc_json),
                )
            else:
                self.hwc = KR300HWC(default_hwc_params(), enabled=True)
        self.payload = payload if payload is not None else KR300PayloadModel(default_payload(), enabled=True)
        self.hwc_gain_j2 = 1.0
        self.residual_enabled = bool(residual_enabled)
        self.residual_clip_nm = np.asarray(
            residual_clip_nm if residual_clip_nm is not None else np.array([15.0, 30.0, 30.0, 8.0, 8.0, 8.0], dtype=float),
            dtype=float,
        )
        self.residual_model_path = Path(residual_model_path) if residual_model_path is not None else (Path(__file__).resolve().parent / "params/residual_transformer_noobs.pt")
        self.residual_infer: KR300ResidualInfer | None = None
        self._residual_warned = False
        if param_snapshot_path is not None:
            self._load_identified_params(Path(param_snapshot_path))
        self._init_residual_infer()

    def _init_residual_infer(self) -> None:
        if not self.residual_enabled:
            self.residual_infer = None
            return
        self.residual_infer = KR300ResidualInfer(
            model_path=self.residual_model_path,
            residual_clip_nm=self.residual_clip_nm,
        )
        if not self.residual_infer.enabled and not self._residual_warned:
            warnings.warn("Residual model unavailable; falling back to pure physics.", RuntimeWarning, stacklevel=2)
            self._residual_warned = True

    def _load_identified_params(self, snapshot_path: Path) -> None:
        if not snapshot_path.exists():
            raise FileNotFoundError(f"param snapshot not found: {snapshot_path}")
        obj = json.loads(snapshot_path.read_text(encoding="utf-8"))
        dp = obj.get("drivetrain_params")
        fp = obj.get("friction_params")
        obs = obj.get("observation_layer")
        hwc_gain_j2 = obj.get("hwc_gain_j2")
        residual_model = obj.get("residual_model")
        if dp is not None:
            drive = default_drive_params()
            drive.gear_ratio = np.asarray(dp["gear_ratio"], dtype=float)
            drive.efficiency = np.asarray(dp["efficiency"], dtype=float)
            drive.motor_inertia = np.asarray(dp["motor_inertia"], dtype=float)
            drive.validate()
            self.drivetrain = KR300DriveTrain(drive)
        if fp is not None:
            fric = FrictionParams(
                tau_c=np.asarray(fp["tau_c"], dtype=float),
                b_viscous=np.asarray(fp["b_viscous"], dtype=float),
                sign_smooth=np.asarray(fp["sign_smooth"], dtype=float),
                tau_static=None if fp.get("tau_static") is None else np.asarray(fp["tau_static"], dtype=float),
                v_stribeck=None if fp.get("v_stribeck") is None else np.asarray(fp["v_stribeck"], dtype=float),
            )
            fric.validate()
            self.friction = KR300FrictionModel(fric, enable_stribeck=False)
        if obs is not None:
            warnings.warn(
                "observation_layer in snapshot is deprecated and ignored; pure physics path is used.",
                RuntimeWarning,
                stacklevel=2,
            )
        if hwc_gain_j2 is not None:
            self.hwc_gain_j2 = float(hwc_gain_j2)
        if residual_model is not None:
            self.residual_enabled = bool(residual_model.get("enabled_default", self.residual_enabled))
            mp = residual_model.get("model_path")
            if mp:
                self.residual_model_path = Path(mp)
                if not self.residual_model_path.is_absolute():
                    self.residual_model_path = Path(__file__).resolve().parent / self.residual_model_path
            clip = residual_model.get("residual_clip_nm")
            if clip is not None:
                arr = np.asarray(clip, dtype=float)
                if arr.shape == (6,):
                    self.residual_clip_nm = arr

    def _to_motor(self, tau_joint: np.ndarray) -> np.ndarray:
        return self.drivetrain.tau_joint_to_motor(tau_joint)

    def _residual_features_single(
        self,
        q_j: np.ndarray,
        qdot_j: np.ndarray,
        qddot_j: np.ndarray,
        tau_rigid_joint: np.ndarray,
        tau_ref_joint: np.ndarray,
        tau_fric_joint: np.ndarray,
        tau_hwc_joint: np.ndarray,
        tau_payload_joint: np.ndarray,
        tau_phys_motor: np.ndarray,
    ) -> np.ndarray:
        return np.concatenate(
            [
                q_j,
                qdot_j,
                qddot_j,
                self._to_motor(tau_rigid_joint),
                self._to_motor(tau_ref_joint),
                self._to_motor(tau_fric_joint),
                self._to_motor(tau_hwc_joint),
                self._to_motor(tau_payload_joint),
                tau_phys_motor,
            ],
            axis=0,
        )

    @staticmethod
    def _ensure_vec6(x: np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        if arr.shape != (6,):
            raise ValueError(f"{name} must have shape (6,), got {arr.shape}")
        return arr

    def compute(self, q_j: np.ndarray, qdot_j: np.ndarray, qddot_j: np.ndarray, output_side: OutputSide = "joint") -> InverseDynamicsResult:
        q_j = self._ensure_vec6(q_j, "q_j")
        qdot_j = self._ensure_vec6(qdot_j, "qdot_j")
        qddot_j = self._ensure_vec6(qddot_j, "qddot_j")

        tau_rigid = self.rbd.inverse_dynamics_layer1(q_j, qdot_j, qddot_j)
        # Layer-2 reflected inertia term (joint-side)
        tau_reflected = self.drivetrain.reflected_inertia_joint_side() * qddot_j
        tau_friction = self.friction.torque(qdot_j)
        tau_hwc = self.hwc.torque_vector(q_j)
        tau_hwc[1] = tau_hwc[1] * float(self.hwc_gain_j2)
        tau_payload = self.payload.torque_contribution(self.rbd, q_j, qdot_j, qddot_j)

        tau_total_joint = tau_rigid + tau_reflected + tau_friction + tau_hwc + tau_payload
        tau_phys_motor = self.drivetrain.tau_joint_to_motor(tau_total_joint)
        tau_residual_motor = np.zeros(6, dtype=float)
        if self.residual_enabled and self.residual_infer is not None and self.residual_infer.enabled:
            feats = self._residual_features_single(
                q_j=q_j,
                qdot_j=qdot_j,
                qddot_j=qddot_j,
                tau_rigid_joint=tau_rigid,
                tau_ref_joint=tau_reflected,
                tau_fric_joint=tau_friction,
                tau_hwc_joint=tau_hwc,
                tau_payload_joint=tau_payload,
                tau_phys_motor=tau_phys_motor,
            )
            tau_residual_motor = self.residual_infer.predict_step(feats)

        if output_side == "joint":
            tau_total_output = tau_total_joint + self.drivetrain.tau_motor_to_joint(tau_residual_motor)
        elif output_side == "motor":
            tau_total_output = tau_phys_motor + tau_residual_motor
        else:
            raise ValueError(f"Unsupported output_side: {output_side}")

        return InverseDynamicsResult(
            output_side=output_side,
            tau_rigid_joint=tau_rigid,
            tau_reflected_inertia_joint=tau_reflected,
            tau_friction_joint=tau_friction,
            tau_hwc_joint=tau_hwc,
            tau_payload_joint=tau_payload,
            tau_residual_motor=tau_residual_motor,
            tau_total_joint=tau_total_joint,
            tau_total_output=tau_total_output,
        )

    def batch_compute(
        self,
        q_batch: np.ndarray,
        qdot_batch: np.ndarray,
        qddot_batch: np.ndarray,
        output_side: OutputSide = "joint",
    ) -> dict[str, np.ndarray]:
        q_batch = np.asarray(q_batch, dtype=float)
        qdot_batch = np.asarray(qdot_batch, dtype=float)
        qddot_batch = np.asarray(qddot_batch, dtype=float)
        if q_batch.ndim != 2 or q_batch.shape[1] != 6:
            raise ValueError(f"q_batch must have shape (B,6), got {q_batch.shape}")
        if qdot_batch.shape != q_batch.shape or qddot_batch.shape != q_batch.shape:
            raise ValueError("qdot_batch and qddot_batch must match q_batch shape")

        B = q_batch.shape[0]
        keys = [
            "tau_rigid_joint",
            "tau_reflected_inertia_joint",
            "tau_friction_joint",
            "tau_hwc_joint",
            "tau_payload_joint",
            "tau_residual_motor",
            "tau_total_joint",
            "tau_total_output",
        ]
        out = {k: np.zeros((B, 6), dtype=float) for k in keys}
        for i in range(B):
            q_j = q_batch[i]
            qdot_j = qdot_batch[i]
            qddot_j = qddot_batch[i]
            tau_rigid = self.rbd.inverse_dynamics_layer1(q_j, qdot_j, qddot_j)
            tau_reflected = self.drivetrain.reflected_inertia_joint_side() * qddot_j
            tau_friction = self.friction.torque(qdot_j)
            tau_hwc = self.hwc.torque_vector(q_j)
            tau_hwc[1] = tau_hwc[1] * float(self.hwc_gain_j2)
            tau_payload = self.payload.torque_contribution(self.rbd, q_j, qdot_j, qddot_j)
            tau_total_joint = tau_rigid + tau_reflected + tau_friction + tau_hwc + tau_payload
            out["tau_rigid_joint"][i] = tau_rigid
            out["tau_reflected_inertia_joint"][i] = tau_reflected
            out["tau_friction_joint"][i] = tau_friction
            out["tau_hwc_joint"][i] = tau_hwc
            out["tau_payload_joint"][i] = tau_payload
            out["tau_total_joint"][i] = tau_total_joint

        tau_phys_motor = np.vstack([self.drivetrain.tau_joint_to_motor(out["tau_total_joint"][i]) for i in range(B)])
        tau_residual_motor = np.zeros((B, 6), dtype=float)
        if self.residual_enabled and self.residual_infer is not None and self.residual_infer.enabled:
            self.residual_infer.reset()
            tau_rigid_m = np.vstack([self.drivetrain.tau_joint_to_motor(out["tau_rigid_joint"][i]) for i in range(B)])
            tau_ref_m = np.vstack([self.drivetrain.tau_joint_to_motor(out["tau_reflected_inertia_joint"][i]) for i in range(B)])
            tau_fric_m = np.vstack([self.drivetrain.tau_joint_to_motor(out["tau_friction_joint"][i]) for i in range(B)])
            tau_hwc_m = np.vstack([self.drivetrain.tau_joint_to_motor(out["tau_hwc_joint"][i]) for i in range(B)])
            tau_payload_m = np.vstack([self.drivetrain.tau_joint_to_motor(out["tau_payload_joint"][i]) for i in range(B)])
            feat = np.hstack([q_batch, qdot_batch, qddot_batch, tau_rigid_m, tau_ref_m, tau_fric_m, tau_hwc_m, tau_payload_m, tau_phys_motor])
            tau_residual_motor = self.residual_infer.predict_sequence(feat)
        out["tau_residual_motor"] = tau_residual_motor
        if output_side == "joint":
            out["tau_total_output"] = out["tau_total_joint"] + np.vstack([self.drivetrain.tau_motor_to_joint(tau_residual_motor[i]) for i in range(B)])
        elif output_side == "motor":
            out["tau_total_output"] = tau_phys_motor + tau_residual_motor
        else:
            raise ValueError(f"Unsupported output_side: {output_side}")
        return out
