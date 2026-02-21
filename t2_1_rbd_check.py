#!/usr/bin/env python3
"""Generate T2.1 rigid-body dynamics validation report."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kr300_rigid_body_dynamics import KR300RigidBodyDynamics


def main():
    xml = Path(__file__).resolve().parent / "kr300_r2500_ultra_good.xml"
    rbd = KR300RigidBodyDynamics(xml)

    q_sym = np.array([0.2, -0.1, 0.3, -0.2, 0.15, -0.05], dtype=float)
    M = rbd.mass_matrix(q_sym)
    sym_err = float(np.max(np.abs(M - M.T)))

    q_grav = np.array([0.1, -0.2, 0.3, 0.05, -0.1, 0.2], dtype=float)
    tau_zero = rbd.inverse_dynamics_layer1(q_grav, np.zeros(6), np.zeros(6))
    g = rbd.gravity_vector(q_grav)
    gravity_err = float(np.max(np.abs(tau_zero - g)))

    report = f"""# T2.1 刚体动力学检查报告

- 运行环境：conda `nerd_py310`
- 模型：`{xml}`

## 指标
- M(q) 对称性最大误差：{sym_err:.12e}
- 零速度重力一致性最大误差：{gravity_err:.12e}

## 结论
- M(q) 对称性检查：{"PASS" if sym_err <= 1e-6 else "FAIL"}
- 零速度重力检查：{"PASS" if gravity_err <= 1e-6 else "FAIL"}
"""
    out = Path(__file__).resolve().parent / "reports/t2_1_rbd_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"[T2.1] report generated: {out}")


if __name__ == "__main__":
    main()

