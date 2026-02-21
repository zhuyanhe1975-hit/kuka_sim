#!/usr/bin/env python3
"""Transformer residual model for KR300 torque correction.

Model convention:
- Input: x_seq, shape (B, T, F)
- Output: delta_tau, shape (B, 6), motor-side Nm residual on last step.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ResidualTransformerConfig:
    input_dim: int
    d_model: int = 128
    n_head: int = 4
    n_layer: int = 3
    dropout: float = 0.1
    max_len: int = 256
    output_dim: int = 6


class KR300ResidualTransformer(nn.Module):
    """Small transformer encoder for additive torque residual prediction."""

    def __init__(self, cfg: ResidualTransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.input_dim, cfg.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.max_len, cfg.d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_head,
            dim_feedforward=cfg.d_model * 4,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layer)
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.output_dim),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Predict last-step residual.

        Args:
            x_seq: (B, T, F)
        Returns:
            delta_tau: (B, 6)
        """
        if x_seq.ndim != 3:
            raise ValueError(f"x_seq must be (B,T,F), got {tuple(x_seq.shape)}")
        _, t, _ = x_seq.shape
        if t > self.cfg.max_len:
            raise ValueError(f"Sequence length {t} > max_len {self.cfg.max_len}")
        h = self.in_proj(x_seq) + self.pos_embed[:, :t, :]
        z = self.encoder(h)
        out = self.head(z[:, -1, :])
        return out

