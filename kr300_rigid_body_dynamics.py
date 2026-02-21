#!/usr/bin/env python3
"""Layer-1 rigid-body dynamics interface for KR300 using MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np


JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


@dataclass
class RigidBodyTerms:
    """Layer-1 terms on joint side.

    - M: joint-space inertia matrix, shape (6, 6)
    - cqd: Coriolis/centrifugal term C(q, qdot)qdot, shape (6,)
    - g: gravity term g(q), shape (6,)
    """

    M: np.ndarray
    cqd: np.ndarray
    g: np.ndarray


class KR300RigidBodyDynamics:
    """KR300 rigid-body dynamics provider.

    Frame convention:
    - Joint-space generalized coordinates (joint-side) for J1..J6.
    Reference frame:
    - Robot joint coordinates as defined in MJCF (`kr300_r2500_ultra_good.xml`).
    Side convention:
    - Inputs/outputs are joint-side q, qdot, qddot and tau.
    """

    def __init__(self, xml_path: str | Path):
        self.xml_path = str(xml_path)
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, self.data)

        qadr: list[int] = []
        vadr: list[int] = []
        for name in JOINT_NAMES:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"Joint not found in model: {name}")
            qadr.append(int(self.model.jnt_qposadr[jid]))
            vadr.append(int(self.model.jnt_dofadr[jid]))
        self.qadr = np.asarray(qadr, dtype=int)
        self.vadr = np.asarray(vadr, dtype=int)

    def _set_joint_state(self, q: np.ndarray, qdot: np.ndarray | None = None) -> None:
        if q.shape != (6,):
            raise ValueError(f"q must have shape (6,), got {q.shape}")
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        self.data.qpos[self.qadr] = q
        if qdot is not None:
            if qdot.shape != (6,):
                raise ValueError(f"qdot must have shape (6,), got {qdot.shape}")
            self.data.qvel[self.vadr] = qdot

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        """Compute M(q) for J1..J6, shape (6, 6), units kg*m^2 in joint space."""
        self._set_joint_state(np.asarray(q, dtype=float))
        mujoco.mj_forward(self.model, self.data)

        M_full = np.zeros((self.model.nv, self.model.nv), dtype=float)
        mujoco.mj_fullM(self.model, M_full, self.data.qM)
        return M_full[np.ix_(self.vadr, self.vadr)]

    def gravity_vector(self, q: np.ndarray) -> np.ndarray:
        """Compute g(q), shape (6,), units Nm (joint-side)."""
        self._set_joint_state(np.asarray(q, dtype=float), qdot=np.zeros(6))
        mujoco.mj_forward(self.model, self.data)
        # qfrc_bias contains C(q,qdot)qdot + g(q). With qdot=0 -> g(q).
        return self.data.qfrc_bias[self.vadr].copy()

    def coriolis_centrifugal(self, q: np.ndarray, qdot: np.ndarray) -> np.ndarray:
        """Compute C(q,qdot)qdot, shape (6,), units Nm (joint-side)."""
        q = np.asarray(q, dtype=float)
        qdot = np.asarray(qdot, dtype=float)
        self._set_joint_state(q, qdot=qdot)
        mujoco.mj_forward(self.model, self.data)
        bias = self.data.qfrc_bias[self.vadr].copy()
        g = self.gravity_vector(q)
        return bias - g

    def terms(self, q: np.ndarray, qdot: np.ndarray) -> RigidBodyTerms:
        """Return Layer-1 terms: M(q), C(q,qdot)qdot, g(q)."""
        q = np.asarray(q, dtype=float)
        qdot = np.asarray(qdot, dtype=float)
        M = self.mass_matrix(q)
        g = self.gravity_vector(q)
        cqd = self.coriolis_centrifugal(q, qdot)
        return RigidBodyTerms(M=M, cqd=cqd, g=g)

    def inverse_dynamics_layer1(self, q: np.ndarray, qdot: np.ndarray, qddot: np.ndarray) -> np.ndarray:
        """Compute tau = M(q)qddot + C(q,qdot)qdot + g(q), shape (6,), units Nm."""
        q = np.asarray(q, dtype=float)
        qdot = np.asarray(qdot, dtype=float)
        qddot = np.asarray(qddot, dtype=float)
        t = self.terms(q, qdot)
        return t.M @ qddot + t.cqd + t.g

    def batch_inverse_dynamics_layer1(
        self, q_batch: np.ndarray, qdot_batch: np.ndarray, qddot_batch: np.ndarray
    ) -> np.ndarray:
        """Batch version of inverse dynamics, returns shape (B, 6)."""
        q_batch = np.asarray(q_batch, dtype=float)
        qdot_batch = np.asarray(qdot_batch, dtype=float)
        qddot_batch = np.asarray(qddot_batch, dtype=float)
        if q_batch.ndim != 2 or q_batch.shape[1] != 6:
            raise ValueError(f"q_batch must have shape (B, 6), got {q_batch.shape}")
        if qdot_batch.shape != q_batch.shape or qddot_batch.shape != q_batch.shape:
            raise ValueError("qdot_batch and qddot_batch must match q_batch shape")

        out = np.zeros_like(q_batch)
        for i in range(q_batch.shape[0]):
            out[i] = self.inverse_dynamics_layer1(q_batch[i], qdot_batch[i], qddot_batch[i])
        return out


def default_rbd() -> KR300RigidBodyDynamics:
    """Construct dynamics object with project default MJCF."""
    xml = Path(__file__).resolve().parent / "kr300_r2500_ultra_good.xml"
    return KR300RigidBodyDynamics(xml)


def sample_batch(iterable: Iterable[np.ndarray]) -> np.ndarray:
    """Utility for building a (B,6) batch from iterable vectors."""
    arr = np.asarray(list(iterable), dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"Expected (B,6) array, got {arr.shape}")
    return arr

