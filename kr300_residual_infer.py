#!/usr/bin/env python3
"""Residual inference wrapper for KR300."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import torch

from kr300_residual_model import KR300ResidualTransformer, ResidualTransformerConfig


def clip_residual(delta_tau: np.ndarray, clip_nm: np.ndarray) -> np.ndarray:
    clip_nm = np.asarray(clip_nm, dtype=float).reshape(1, 6)
    return np.clip(delta_tau, -clip_nm, clip_nm)


class KR300ResidualInfer:
    """Load and run the residual model with optional online history buffer."""

    def __init__(
        self,
        model_path: str | Path,
        residual_clip_nm: np.ndarray,
        device: str = "cpu",
    ):
        self.model_path = Path(model_path)
        self.device = device
        self.residual_clip_nm = np.asarray(residual_clip_nm, dtype=float)
        if self.residual_clip_nm.shape != (6,):
            raise ValueError("residual_clip_nm must have shape (6,)")
        self.enabled = False
        self.window_length = 1
        self.input_dim = 0
        self._buf: deque[np.ndarray] = deque(maxlen=1)
        self.model: KR300ResidualTransformer | None = None
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            warnings.warn(f"Residual model not found: {self.model_path}, fallback to pure physics.", RuntimeWarning, stacklevel=2)
            self.enabled = False
            return
        obj = torch.load(self.model_path, map_location=self.device)
        cfg_obj: dict[str, Any] = obj["model_cfg"]
        model_cfg = ResidualTransformerConfig(**cfg_obj)
        model = KR300ResidualTransformer(model_cfg)
        model.load_state_dict(obj["state_dict"])
        model.to(self.device)
        model.eval()
        self.model = model
        self.window_length = int(obj.get("window_length", model_cfg.max_len))
        self.input_dim = int(model_cfg.input_dim)
        self._buf = deque(maxlen=self.window_length)
        self.enabled = True

    def reset(self) -> None:
        self._buf.clear()

    def _predict_window(self, x_win: np.ndarray) -> np.ndarray:
        if not self.enabled or self.model is None:
            return np.zeros((x_win.shape[0], 6), dtype=float)
        xt = torch.tensor(x_win, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            y = self.model(xt).cpu().numpy()
        return clip_residual(y, self.residual_clip_nm)

    def predict_step(self, x_feat: np.ndarray) -> np.ndarray:
        """Online single-step prediction with history buffer."""
        x_feat = np.asarray(x_feat, dtype=float).reshape(-1)
        if self.input_dim > 0 and x_feat.shape[0] != self.input_dim:
            raise ValueError(f"Feature dim mismatch: got {x_feat.shape[0]}, expected {self.input_dim}")
        self._buf.append(x_feat.copy())
        if len(self._buf) < self.window_length:
            pad = [self._buf[0]] * (self.window_length - len(self._buf))
            win = np.stack(pad + list(self._buf), axis=0)
        else:
            win = np.stack(list(self._buf), axis=0)
        return self._predict_window(win[None, ...])[0]

    def predict_sequence(self, x_seq: np.ndarray) -> np.ndarray:
        """Predict residual for a full sequence.

        Args:
            x_seq: (B, F)
        Returns:
            delta_tau: (B, 6)
        """
        x_seq = np.asarray(x_seq, dtype=float)
        if x_seq.ndim != 2:
            raise ValueError(f"x_seq must be (B,F), got {x_seq.shape}")
        b, f = x_seq.shape
        if self.input_dim > 0 and f != self.input_dim:
            raise ValueError(f"Feature dim mismatch: got {f}, expected {self.input_dim}")
        if not self.enabled:
            return np.zeros((b, 6), dtype=float)
        xpad = np.vstack([np.repeat(x_seq[[0]], self.window_length - 1, axis=0), x_seq])
        idx = np.arange(b)[:, None] + np.arange(self.window_length)[None, :]
        wins = xpad[idx]  # (B, T, F)
        out = np.zeros((b, 6), dtype=float)
        chunk = 2048
        for s in range(0, b, chunk):
            e = min(b, s + chunk)
            out[s:e] = self._predict_window(wins[s:e])
        # Keep tail for future online calls.
        self._buf.clear()
        tail = x_seq[-(self.window_length - 1) :] if self.window_length > 1 else x_seq[-1:]
        for i in range(tail.shape[0]):
            self._buf.append(tail[i].copy())
        return out
