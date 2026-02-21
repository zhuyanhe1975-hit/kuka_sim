#!/usr/bin/env python3
"""Time alignment helpers for KR300 identification datasets."""

from __future__ import annotations

import numpy as np


def estimate_dt_seconds(time: np.ndarray) -> float:
    """Estimate median sample time from a 1D time array."""
    if time.ndim != 1:
        raise ValueError("`time` must be 1D")
    if time.size < 2:
        return float("nan")
    return float(np.median(np.diff(time)))


def shift_inputs_against_output(
    x: np.ndarray, y: np.ndarray, shift_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Shift input `x` earlier relative to output `y` and trim equally.

    Convention:
    - `shift_samples > 0`: use x[k-shift] to explain y[k].
    - Returns aligned arrays with matching length along time axis.
    """
    if shift_samples < 0:
        raise ValueError("shift_samples must be >= 0")
    if x.shape[-1] != y.shape[-1]:
        raise ValueError("x and y must have same time length before alignment")

    if shift_samples == 0:
        return x, y
    if x.shape[-1] <= shift_samples:
        raise ValueError("time length must be larger than shift_samples")

    x_aligned = x[..., :-shift_samples]
    y_aligned = y[..., shift_samples:]
    return x_aligned, y_aligned

