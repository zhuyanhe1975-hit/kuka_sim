#!/usr/bin/env python3
"""Hydraulic Weight Counterbalance (HWC) model for KR300 (joint 2 only)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np


@dataclass
class HWCParams:
    """Static hydraulic counterbalance parameters.

    Geometry follows the paper appendix notation:
    - D: joint-center to HWC attachment distance (m)
    - k: HWC attachment radius (m)
    - l = D - k (derived baseline length)

    Pressure model:
    - p(q2) = mN * Z * RS * TN / (Vmax - dl(q2) * A)
    - tau_h2 = h(q2) * p(q2) * A
    """

    D: float
    k: float
    mN: float
    Z: float
    RS: float
    TN: float
    Vmax: float
    A: float

    def validate(self) -> None:
        if self.D <= 0 or self.k <= 0:
            raise ValueError("D and k must be > 0")
        if self.D <= self.k:
            raise ValueError("Require D > k so that l = D-k > 0")
        if any(x <= 0 for x in (self.mN, self.Z, self.RS, self.TN, self.Vmax, self.A)):
            raise ValueError("mN, Z, RS, TN, Vmax, A must be > 0")


@dataclass
class HWCEquivalentParams:
    """Equivalent HWC model parameters identified from data."""

    D: float
    k: float
    alpha: float
    beta: float
    q2_offset: float = 0.0

    def validate(self) -> None:
        if self.D <= 0 or self.k <= 0 or self.D <= self.k:
            raise ValueError("Require D > k > 0")
        if self.alpha <= 0:
            raise ValueError("alpha must be > 0")
        if self.beta < 0:
            raise ValueError("beta must be >= 0")


def equivalent_params_from_json(path: str | Path) -> HWCEquivalentParams:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    geom = obj["geometry"]
    p = obj["identified_equivalent_params"]
    ep = HWCEquivalentParams(
        D=float(geom["D"]),
        k=float(geom["k"]),
        alpha=float(p["alpha"]),
        beta=float(p["beta"]),
        q2_offset=float(p.get("q2_offset", 0.0)),
    )
    ep.validate()
    return ep


def default_params() -> HWCParams:
    """Engineering 1.0 default placeholders.

    Values are physically plausible placeholders until calibrated from real pressure data.
    """
    p = HWCParams(
        D=0.70,
        k=0.20,
        mN=0.08,
        Z=1.0,
        RS=296.8,  # Nitrogen specific gas constant [J/(kg*K)]
        TN=293.15,  # 20 degC [K]
        Vmax=0.0035,  # m^3
        A=0.0025,  # m^2
    )
    p.validate()
    return p


class KR300HWC:
    """Static HWC torque model acting only on joint 2."""

    def __init__(
        self,
        params: HWCParams | None = None,
        enabled: bool = True,
        mode: str = "legacy_physics",
        equivalent_params: HWCEquivalentParams | None = None,
    ):
        self.params = params if params is not None else default_params()
        self.params.validate()
        self.enabled = bool(enabled)
        self.mode = mode
        self.equivalent_params = equivalent_params
        if self.mode not in ("legacy_physics", "equivalent"):
            raise ValueError(f"Unsupported HWC mode: {self.mode}")
        if self.mode == "equivalent":
            if self.equivalent_params is None:
                raise ValueError("equivalent mode requires equivalent_params")
            self.equivalent_params.validate()

    @property
    def l(self) -> float:
        return self.params.D - self.params.k

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def _dl(self, q2: float) -> float:
        D = self.params.D
        k = self.params.k
        return np.sqrt(D * D + k * k - 2.0 * D * k * np.cos(q2)) - self.l

    def _h(self, q2: float) -> float:
        dl = self._dl(q2)
        return (self.params.D * self.params.k * np.sin(q2)) / (self.l + dl)

    def _pressure(self, q2: float) -> float:
        dl = self._dl(q2)
        denom = self.params.Vmax - dl * self.params.A
        if denom <= 1e-12:
            # Avoid non-physical singularity in placeholder parameter range.
            denom = 1e-12
        return (self.params.mN * self.params.Z * self.params.RS * self.params.TN) / denom

    @staticmethod
    def _dl_equiv(q2: float, D: float, k: float) -> float:
        l = D - k
        return np.sqrt(D * D + k * k - 2.0 * D * k * np.cos(q2)) - l

    @staticmethod
    def _h_equiv(q2: float, D: float, k: float) -> float:
        l = D - k
        dl = KR300HWC._dl_equiv(q2, D, k)
        return (D * k * np.sin(q2)) / (l + dl)

    def _torque_joint2_equivalent(self, q2: float) -> float:
        p = self.equivalent_params
        assert p is not None
        q2e = float(q2 + p.q2_offset)
        dl = self._dl_equiv(q2e, p.D, p.k)
        denom = 1.0 - p.beta * dl
        denom = max(denom, 1e-6)
        h = self._h_equiv(q2e, p.D, p.k)
        return float(h * p.alpha / denom)

    def torque_joint2(self, q2: float) -> float:
        """Return HWC torque contribution on joint 2, units Nm."""
        if not self.enabled:
            return 0.0
        if self.mode == "equivalent":
            return self._torque_joint2_equivalent(q2)
        p = self._pressure(q2)
        return self._h(q2) * p * self.params.A

    def torque_vector(self, q_j: np.ndarray) -> np.ndarray:
        """Return joint-side HWC torque vector, shape (6,), only J2 may be non-zero."""
        q_j = np.asarray(q_j, dtype=float)
        if q_j.shape != (6,):
            raise ValueError(f"q_j must have shape (6,), got {q_j.shape}")
        out = np.zeros(6, dtype=float)
        out[1] = self.torque_joint2(float(q_j[1]))
        return out

    def to_json(self, path: str | Path) -> None:
        p = Path(path)
        obj = {
            "mode": self.mode,
            "enabled": self.enabled,
            "D": self.params.D,
            "k": self.params.k,
            "mN": self.params.mN,
            "Z": self.params.Z,
            "RS": self.params.RS,
            "TN": self.params.TN,
            "Vmax": self.params.Vmax,
            "A": self.params.A,
            "equivalent": None
            if self.equivalent_params is None
            else {
                "D": self.equivalent_params.D,
                "k": self.equivalent_params.k,
                "alpha": self.equivalent_params.alpha,
                "beta": self.equivalent_params.beta,
                "q2_offset": self.equivalent_params.q2_offset,
            },
        }
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
