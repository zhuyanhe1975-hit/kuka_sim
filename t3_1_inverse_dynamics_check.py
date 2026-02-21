#!/usr/bin/env python3
"""Generate T3.1 inverse dynamics aggregator report."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kr300_inverse_dynamics import KR300InverseDynamics


def main():
    idyn = KR300InverseDynamics()

    q = np.array([0.2, -0.3, 0.25, 0.1, -0.05, 0.2], dtype=float)
    qdot = np.array([0.1, -0.05, 0.15, 0.05, -0.02, 0.1], dtype=float)
    qddot = np.array([0.2, -0.1, 0.15, 0.05, -0.03, 0.08], dtype=float)

    rj = idyn.compute(q, qdot, qddot, output_side="joint")
    rm = idyn.compute(q, qdot, qddot, output_side="motor")

    sum_err = float(
        np.max(
            np.abs(
                (
                    rj.tau_rigid_joint
                    + rj.tau_reflected_inertia_joint
                    + rj.tau_friction_joint
                    + rj.tau_hwc_joint
                    + rj.tau_payload_joint
                )
                - rj.tau_total_joint
            )
        )
    )
    side_rt_err = float(
        np.max(np.abs(idyn.drivetrain.tau_motor_to_joint(rm.tau_total_output) - rj.tau_total_joint))
    )

    B = 5
    out = idyn.batch_compute(
        q_batch=np.tile(q[None, :], (B, 1)),
        qdot_batch=np.tile(qdot[None, :], (B, 1)),
        qddot_batch=np.tile(qddot[None, :], (B, 1)),
        output_side="joint",
    )
    batch_shape_ok = out["tau_total_output"].shape == (B, 6)

    report = f"""# T3.1 逆动力学聚合器检查报告

- 运行环境：conda `nerd_py310`

## 输出侧别
- 支持：`joint-side` 与 `motor-side`
- 当前检查：joint 输出 + motor 输出往返一致性

## 指标
- 分层扭矩和总扭矩一致误差（max abs）：{sum_err:.12e}
- 侧别映射往返误差（max abs）：{side_rt_err:.12e}
- 批量输出 shape：{out['tau_total_output'].shape}

## 结论
- 分项扭矩分解输出：{"PASS" if sum_err <= 1e-10 else "FAIL"}
- 侧别明确且映射一致：{"PASS" if side_rt_err <= 1e-8 else "FAIL"}
- 轨迹批输入可用：{"PASS" if batch_shape_ok else "FAIL"}
"""
    out_path = Path(__file__).resolve().parent / "reports/t3_1_inverse_dynamics_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"[T3.1] report generated: {out_path}")


if __name__ == "__main__":
    main()

