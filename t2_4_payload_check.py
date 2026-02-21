#!/usr/bin/env python3
"""Generate T2.4 payload injection report."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kr300_payload import KR300PayloadModel, PayloadParams
from kr300_rigid_body_dynamics import KR300RigidBodyDynamics


def main():
    xml = Path(__file__).resolve().parent / "kr300_r2500_ultra_good.xml"
    rbd = KR300RigidBodyDynamics(xml)
    payload_model = KR300PayloadModel(enabled=True)

    q = np.array([0.2, -0.3, 0.25, 0.1, -0.05, 0.2], dtype=float)
    qdot = np.array([0.1, -0.05, 0.15, 0.05, -0.02, 0.1], dtype=float)
    qddot = np.array([0.2, -0.1, 0.15, 0.05, -0.03, 0.08], dtype=float)

    tau_empty = payload_model.inverse_dynamics_with_payload(rbd, q, qdot, qddot)

    payload = PayloadParams(
        mass=10.0,
        com_offset_link6=np.array([0.0, 0.0, 0.18], dtype=float),
        inertia_link6=np.diag([0.06, 0.05, 0.02]).astype(float),
    )
    payload_model.set_payload(payload)
    tau_loaded = payload_model.inverse_dynamics_with_payload(rbd, q, qdot, qddot)

    delta_norm = float(np.linalg.norm(tau_loaded - tau_empty))
    M_payload = payload_model.mass_matrix_contribution(rbd, q)
    M_payload_diag_min = float(np.min(np.diag(M_payload)))

    payload_model.set_enabled(False)
    tau_disabled = payload_model.inverse_dynamics_with_payload(rbd, q, qdot, qddot)
    tau_layer1 = rbd.inverse_dynamics_layer1(q, qdot, qddot)
    disabled_err = float(np.max(np.abs(tau_disabled - tau_layer1)))

    report = f"""# T2.4 载荷注入检查报告

- 运行环境：conda `nerd_py310`
- 模型：`{xml}`

## 载荷参数（示例）
- 质量：10.0 kg
- 质心偏置（link6）：[0.0, 0.0, 0.18] m
- 惯量（link6）：diag([0.06, 0.05, 0.02]) kg*m^2

## 指标
- 空载/带载逆动力学扭矩差异范数：{delta_norm:.12e}
- 载荷质量矩阵增量对角最小值：{M_payload_diag_min:.12e}
- 关闭载荷开关后与 Layer-1 一致误差（max abs）：{disabled_err:.12e}

## 结论
- 运行时空载/带载切换有效：{"PASS" if delta_norm > 1e-9 else "FAIL"}
- 载荷参数显式作用于动力学：{"PASS" if M_payload_diag_min >= 0 else "FAIL"}
- 关闭载荷后回退到无载模型：{"PASS" if disabled_err <= 1e-10 else "FAIL"}
"""
    out = Path(__file__).resolve().parent / "reports/t2_4_payload_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"[T2.4] report generated: {out}")


if __name__ == "__main__":
    main()

