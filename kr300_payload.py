#!/usr/bin/env python3
"""Layer-4 payload model for KR300 with runtime injection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import mujoco
import numpy as np

from kr300_rigid_body_dynamics import KR300RigidBodyDynamics


@dataclass
class PayloadParams:
    """Payload parameters in link6 frame.

    - mass: kg
    - com_offset_link6: meters, shape (3,)
    - inertia_link6: kg*m^2, shape (3,3), around payload CoM in link6 frame
    """

    mass: float
    com_offset_link6: np.ndarray
    inertia_link6: np.ndarray

    def validate(self) -> None:
        if self.mass < 0:
            raise ValueError("mass must be >= 0")
        if self.com_offset_link6.shape != (3,):
            raise ValueError("com_offset_link6 must have shape (3,)")
        if self.inertia_link6.shape != (3, 3):
            raise ValueError("inertia_link6 must have shape (3,3)")
        if not np.allclose(self.inertia_link6, self.inertia_link6.T, atol=1e-12):
            raise ValueError("inertia_link6 must be symmetric")


def default_payload() -> PayloadParams:
    """Engineering 1.0 default payload: empty."""
    p = PayloadParams(
        mass=0.0,
        com_offset_link6=np.zeros(3, dtype=float),
        inertia_link6=np.zeros((3, 3), dtype=float),
    )
    p.validate()
    return p


class KR300PayloadModel:
    """Runtime-injectable payload model."""

    def __init__(self, payload: PayloadParams | None = None, enabled: bool = True):
        self.payload = payload if payload is not None else default_payload()
        self.payload.validate()
        self.enabled = bool(enabled)

    def set_payload(self, payload: PayloadParams) -> None:
        payload.validate()
        self.payload = payload

    def clear_payload(self) -> None:
        self.payload = default_payload()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def _extract_jacobians(
        self, rbd: KR300RigidBodyDynamics, q: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return Jv, Jw, R_link6 for payload CoM point."""
        rbd._set_joint_state(q, np.zeros(6))  # noqa: SLF001 - internal helper in same project
        mujoco.mj_forward(rbd.model, rbd.data)

        body_id = mujoco.mj_name2id(rbd.model, mujoco.mjtObj.mjOBJ_BODY, "link6")
        if body_id < 0:
            raise ValueError("Body link6 not found in model")

        xmat = rbd.data.xmat[body_id].reshape(3, 3).copy()
        xpos = rbd.data.xpos[body_id].copy()
        com_world = xpos + xmat @ self.payload.com_offset_link6

        jacp = np.zeros((3, rbd.model.nv), dtype=float)
        jacr = np.zeros((3, rbd.model.nv), dtype=float)
        mujoco.mj_jac(rbd.model, rbd.data, jacp, jacr, com_world, body_id)

        Jv = jacp[:, rbd.vadr]  # (3,6)
        Jw = jacr[:, rbd.vadr]  # (3,6)
        return Jv, Jw, xmat

    def mass_matrix_contribution(self, rbd: KR300RigidBodyDynamics, q: np.ndarray) -> np.ndarray:
        """Payload contribution to joint-space mass matrix, shape (6,6)."""
        if (not self.enabled) or self.payload.mass <= 0:
            return np.zeros((6, 6), dtype=float)
        Jv, Jw, R = self._extract_jacobians(rbd, q)
        I_world = R @ self.payload.inertia_link6 @ R.T
        M_trans = self.payload.mass * (Jv.T @ Jv)
        M_rot = Jw.T @ I_world @ Jw
        return M_trans + M_rot

    def gravity_contribution(self, rbd: KR300RigidBodyDynamics, q: np.ndarray) -> np.ndarray:
        """Payload gravity contribution to joint torques, shape (6,), Nm."""
        if (not self.enabled) or self.payload.mass <= 0:
            return np.zeros(6, dtype=float)
        Jv, _, _ = self._extract_jacobians(rbd, q)
        g_world = np.array([0.0, 0.0, -9.81], dtype=float)
        # tau = J^T * F, F = m * g_world
        return Jv.T @ (self.payload.mass * g_world)

    def torque_contribution(
        self,
        rbd: KR300RigidBodyDynamics,
        q: np.ndarray,
        qdot: np.ndarray,
        qddot: np.ndarray,
    ) -> np.ndarray:
        """Approximate payload torque contribution.

        1.0 core approximation:
        - Includes mass-matrix and gravity contributions.
        - Omits explicit payload Coriolis/centrifugal term.
        """
        del qdot  # Reserved for future extension.
        M_p = self.mass_matrix_contribution(rbd, q)
        g_p = self.gravity_contribution(rbd, q)
        return M_p @ qddot + g_p

    def inverse_dynamics_with_payload(
        self,
        rbd: KR300RigidBodyDynamics,
        q: np.ndarray,
        qdot: np.ndarray,
        qddot: np.ndarray,
    ) -> np.ndarray:
        """Layer1 + payload torque (joint-side)."""
        tau_l1 = rbd.inverse_dynamics_layer1(q, qdot, qddot)
        tau_p = self.torque_contribution(rbd, q, qdot, qddot)
        return tau_l1 + tau_p

    def to_json(self, path: str | Path) -> None:
        p = Path(path)
        obj = {
            "enabled": self.enabled,
            "mass": self.payload.mass,
            "com_offset_link6": self.payload.com_offset_link6.tolist(),
            "inertia_link6": self.payload.inertia_link6.tolist(),
        }
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

