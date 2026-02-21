#!/usr/bin/env python3
"""Layer-2 drivetrain mapping for KR300 (explicit motor/joint side mapping)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np


@dataclass
class DriveTrainParams:
    """Drive-train parameters (per joint, length=6).

    - gear_ratio: motor->joint speed ratio denominator in qdot_j = qdot_m / gear_ratio
    - efficiency: transmission efficiency in (0, 1], applied on torque path
    - motor_inertia: motor-side inertia (kg*m^2)
    """

    gear_ratio: np.ndarray
    efficiency: np.ndarray
    motor_inertia: np.ndarray

    def validate(self) -> None:
        for name, arr in (
            ("gear_ratio", self.gear_ratio),
            ("efficiency", self.efficiency),
            ("motor_inertia", self.motor_inertia),
        ):
            if arr.shape != (6,):
                raise ValueError(f"{name} must have shape (6,), got {arr.shape}")
        if np.any(self.gear_ratio <= 0):
            raise ValueError("gear_ratio must be > 0")
        if np.any(self.efficiency <= 0) or np.any(self.efficiency > 1.0):
            raise ValueError("efficiency must be within (0, 1]")
        if np.any(self.motor_inertia < 0):
            raise ValueError("motor_inertia must be >= 0")


def default_params() -> DriveTrainParams:
    """Engineering 1.0 default placeholders.

    NOTE:
    - These are placeholders until identified values are available.
    - Mapping remains explicit and auditable in code.
    """
    gear_ratio = np.array([120.0, 140.0, 140.0, 90.0, 90.0, 80.0], dtype=float)
    efficiency = np.array([0.9, 0.9, 0.9, 0.85, 0.85, 0.85], dtype=float)
    motor_inertia = np.array([0.02, 0.02, 0.02, 0.005, 0.005, 0.005], dtype=float)
    p = DriveTrainParams(
        gear_ratio=gear_ratio,
        efficiency=efficiency,
        motor_inertia=motor_inertia,
    )
    p.validate()
    return p


class KR300DriveTrain:
    """Explicit drivetrain mapping between motor-side and joint-side quantities."""

    def __init__(self, params: DriveTrainParams | None = None):
        self.params = params if params is not None else default_params()
        self.params.validate()

    @property
    def gear_ratio(self) -> np.ndarray:
        return self.params.gear_ratio

    @property
    def efficiency(self) -> np.ndarray:
        return self.params.efficiency

    @property
    def motor_inertia(self) -> np.ndarray:
        return self.params.motor_inertia

    def reflected_inertia_joint_side(self) -> np.ndarray:
        """Compute J_ref = J_motor * gear_ratio^2, shape (6,)."""
        return self.motor_inertia * (self.gear_ratio ** 2)

    def tau_motor_to_joint(self, tau_m: np.ndarray) -> np.ndarray:
        """Map motor-side torque to joint-side torque.

        tau_j = eta * gear_ratio * tau_m
        """
        tau_m = np.asarray(tau_m, dtype=float)
        if tau_m.shape != (6,):
            raise ValueError(f"tau_m must have shape (6,), got {tau_m.shape}")
        return self.efficiency * self.gear_ratio * tau_m

    def tau_joint_to_motor(self, tau_j: np.ndarray) -> np.ndarray:
        """Map joint-side torque to motor-side torque."""
        tau_j = np.asarray(tau_j, dtype=float)
        if tau_j.shape != (6,):
            raise ValueError(f"tau_j must have shape (6,), got {tau_j.shape}")
        return tau_j / (self.efficiency * self.gear_ratio)

    def qdot_motor_to_joint(self, qdot_m: np.ndarray) -> np.ndarray:
        """Map motor-side angular velocity to joint-side angular velocity."""
        qdot_m = np.asarray(qdot_m, dtype=float)
        if qdot_m.shape != (6,):
            raise ValueError(f"qdot_m must have shape (6,), got {qdot_m.shape}")
        return qdot_m / self.gear_ratio

    def qdot_joint_to_motor(self, qdot_j: np.ndarray) -> np.ndarray:
        """Map joint-side angular velocity to motor-side angular velocity."""
        qdot_j = np.asarray(qdot_j, dtype=float)
        if qdot_j.shape != (6,):
            raise ValueError(f"qdot_j must have shape (6,), got {qdot_j.shape}")
        return qdot_j * self.gear_ratio

    def augment_mass_matrix_with_reflected_inertia(self, M_joint_layer1: np.ndarray) -> np.ndarray:
        """Return augmented joint-side inertia matrix.

        IMPORTANT:
        - This function does NOT mutate Layer-1 M(q).
        - Reflected inertia is added explicitly as diagonal term in Layer-2.
        """
        M_joint_layer1 = np.asarray(M_joint_layer1, dtype=float)
        if M_joint_layer1.shape != (6, 6):
            raise ValueError(f"M_joint_layer1 must have shape (6,6), got {M_joint_layer1.shape}")
        M2 = M_joint_layer1.copy()
        M2 += np.diag(self.reflected_inertia_joint_side())
        return M2

    def to_json(self, path: str | Path) -> None:
        p = Path(path)
        obj = {
            "gear_ratio": self.gear_ratio.tolist(),
            "efficiency": self.efficiency.tolist(),
            "motor_inertia": self.motor_inertia.tolist(),
        }
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

