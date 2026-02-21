#!/usr/bin/env python3
"""Layer-3 friction model for KR300 (Coulomb + viscous, optional Stribeck hook)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np


@dataclass
class FrictionParams:
    """Per-joint friction parameters (shape: (6,))."""

    tau_c: np.ndarray
    b_viscous: np.ndarray
    sign_smooth: np.ndarray
    # Optional Stribeck parameters (only used when enabled)
    tau_static: np.ndarray | None = None
    v_stribeck: np.ndarray | None = None

    def validate(self) -> None:
        for name, arr in (
            ("tau_c", self.tau_c),
            ("b_viscous", self.b_viscous),
            ("sign_smooth", self.sign_smooth),
        ):
            if arr.shape != (6,):
                raise ValueError(f"{name} must have shape (6,), got {arr.shape}")
        if np.any(self.sign_smooth <= 0):
            raise ValueError("sign_smooth must be > 0")
        if self.tau_static is not None and self.tau_static.shape != (6,):
            raise ValueError("tau_static must have shape (6,)")
        if self.v_stribeck is not None and self.v_stribeck.shape != (6,):
            raise ValueError("v_stribeck must have shape (6,)")
        if self.v_stribeck is not None and np.any(self.v_stribeck <= 0):
            raise ValueError("v_stribeck must be > 0")


def default_params() -> FrictionParams:
    """Engineering 1.0 default friction placeholders."""
    p = FrictionParams(
        tau_c=np.array([8.0, 10.0, 9.0, 3.0, 2.5, 2.0], dtype=float),
        b_viscous=np.array([1.0, 1.2, 1.1, 0.3, 0.25, 0.2], dtype=float),
        sign_smooth=np.array([80.0, 80.0, 80.0, 100.0, 100.0, 100.0], dtype=float),
        tau_static=np.array([10.0, 12.0, 11.0, 3.5, 3.0, 2.5], dtype=float),
        v_stribeck=np.array([0.08, 0.08, 0.08, 0.12, 0.12, 0.12], dtype=float),
    )
    p.validate()
    return p


class KR300FrictionModel:
    """Joint-side friction torque model.

    Core model (enabled by default):
      tau_f = tau_c * tanh(sign_smooth * qdot) + b_viscous * qdot

    Optional Stribeck hook (disabled by default):
      tau_f += (tau_static - tau_c) * exp(-(abs(qdot)/v_stribeck)^2) * tanh(sign_smooth * qdot)
    """

    def __init__(self, params: FrictionParams | None = None, enable_stribeck: bool = False):
        self.params = params if params is not None else default_params()
        self.params.validate()
        self.enable_stribeck = bool(enable_stribeck)

    def set_stribeck_enabled(self, enabled: bool) -> None:
        self.enable_stribeck = bool(enabled)

    def components(self, qdot_j: np.ndarray) -> dict[str, np.ndarray]:
        """Return separable friction components for diagnostics.

        Inputs:
        - qdot_j: joint-side velocity, shape (6,), units rad/s
        """
        qdot_j = np.asarray(qdot_j, dtype=float)
        if qdot_j.shape != (6,):
            raise ValueError(f"qdot_j must have shape (6,), got {qdot_j.shape}")

        sign_soft = np.tanh(self.params.sign_smooth * qdot_j)
        tau_coulomb = self.params.tau_c * sign_soft
        tau_viscous = self.params.b_viscous * qdot_j
        tau_stribeck = np.zeros(6, dtype=float)

        if self.enable_stribeck:
            if self.params.tau_static is None or self.params.v_stribeck is None:
                raise ValueError("Stribeck enabled but tau_static/v_stribeck not set")
            ratio = np.abs(qdot_j) / self.params.v_stribeck
            shape = np.exp(-(ratio ** 2))
            tau_stribeck = (self.params.tau_static - self.params.tau_c) * shape * sign_soft

        tau_total = tau_coulomb + tau_viscous + tau_stribeck
        return {
            "tau_total": tau_total,
            "tau_coulomb": tau_coulomb,
            "tau_viscous": tau_viscous,
            "tau_stribeck": tau_stribeck,
        }

    def torque(self, qdot_j: np.ndarray) -> np.ndarray:
        """Total friction torque, shape (6,), units Nm."""
        return self.components(qdot_j)["tau_total"]

    def to_json(self, path: str | Path) -> None:
        p = Path(path)
        obj = {
            "tau_c": self.params.tau_c.tolist(),
            "b_viscous": self.params.b_viscous.tolist(),
            "sign_smooth": self.params.sign_smooth.tolist(),
            "tau_static": None if self.params.tau_static is None else self.params.tau_static.tolist(),
            "v_stribeck": None if self.params.v_stribeck is None else self.params.v_stribeck.tolist(),
            "enable_stribeck": self.enable_stribeck,
        }
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

