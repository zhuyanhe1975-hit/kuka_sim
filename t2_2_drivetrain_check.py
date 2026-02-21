#!/usr/bin/env python3
"""Generate T2.2 drivetrain mapping report."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kr300_drive_train import KR300DriveTrain, default_params
from kr300_rigid_body_dynamics import KR300RigidBodyDynamics


def main():
    dt = KR300DriveTrain(default_params())
    xml = Path(__file__).resolve().parent / "kr300_r2500_ultra_good.xml"
    rbd = KR300RigidBodyDynamics(xml)

    # Round-trip check for torque mapping.
    tau_j = np.array([10.0, -20.0, 30.0, -4.0, 5.0, -6.0], dtype=float)
    tau_m = dt.tau_joint_to_motor(tau_j)
    tau_j_rt = dt.tau_motor_to_joint(tau_m)
    tau_roundtrip_err = float(np.max(np.abs(tau_j_rt - tau_j)))

    # Layer-1 boundary check: no implicit mutation.
    q = np.array([0.2, -0.1, 0.3, -0.2, 0.15, -0.05], dtype=float)
    M1 = rbd.mass_matrix(q)
    M1_before = M1.copy()
    M2 = dt.augment_mass_matrix_with_reflected_inertia(M1)
    layer1_mutation_err = float(np.max(np.abs(M1 - M1_before)))
    reflected_diag_min = float(np.min(np.diag(M2 - M1_before)))

    report = f"""# T2.2 传动链映射检查报告

- 运行环境：conda `nerd_py310`
- 模型：`{xml}`

## 核心映射
- 扭矩映射：`tau_j = eta * gear_ratio * tau_m`
- 反射惯量：`J_ref = J_motor * gear_ratio^2`

## 指标
- 扭矩映射往返误差（max abs）：{tau_roundtrip_err:.12e}
- Layer-1 质量矩阵被修改误差（max abs）：{layer1_mutation_err:.12e}
- 反射惯量附加对角最小值：{reflected_diag_min:.12e}

## 结论
- 显式扭矩映射可逆性：{"PASS" if tau_roundtrip_err <= 1e-12 else "FAIL"}
- 未在 Layer-1 中隐式注入传动参数：{"PASS" if layer1_mutation_err <= 1e-12 else "FAIL"}
- 反射惯量显式附加：{"PASS" if reflected_diag_min > 0 else "FAIL"}
"""
    out = Path(__file__).resolve().parent / "reports/t2_2_drivetrain_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"[T2.2] report generated: {out}")


if __name__ == "__main__":
    main()

