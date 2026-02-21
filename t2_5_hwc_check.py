#!/usr/bin/env python3
"""Generate T2.5 HWC report (joint-2-only and ablation switch)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kr300_hwc import KR300HWC, default_params


def main():
    hwc = KR300HWC(default_params(), enabled=True)

    q = np.array([0.1, -0.25, 0.2, 0.05, -0.02, 0.1], dtype=float)
    tau_on = hwc.torque_vector(q)
    non_j2_norm = float(np.linalg.norm(tau_on[[0, 2, 3, 4, 5]]))

    q2_neg = np.array([0.0, -0.30, 0.0, 0.0, 0.0, 0.0], dtype=float)
    q2_pos = np.array([0.0, 0.30, 0.0, 0.0, 0.0, 0.0], dtype=float)
    tau_j2_neg = float(hwc.torque_vector(q2_neg)[1])
    tau_j2_pos = float(hwc.torque_vector(q2_pos)[1])
    q2_diff = abs(tau_j2_neg - tau_j2_pos)

    hwc.set_enabled(False)
    tau_off = hwc.torque_vector(q)
    off_norm = float(np.linalg.norm(tau_off))

    report = f"""# T2.5 液压平衡器（HWC）检查报告

- 运行环境：conda `nerd_py310`

## 模型约束
- HWC 仅作用于关节 2（J2）
- 提供启用/禁用开关用于消融

## 指标
- 非 J2 分量范数：{non_j2_norm:.12e}
- J2 在不同姿态下扭矩差异：{q2_diff:.12e}
- 关闭 HWC 后扭矩向量范数：{off_norm:.12e}

## 结论
- 仅 J2 非零贡献：{"PASS" if non_j2_norm <= 1e-12 else "FAIL"}
- J2 扭矩随 q2 变化：{"PASS" if q2_diff > 1e-12 else "FAIL"}
- HWC 开关可消融：{"PASS" if off_norm <= 1e-12 else "FAIL"}
"""
    out = Path(__file__).resolve().parent / "reports/t2_5_hwc_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"[T2.5] report generated: {out}")


if __name__ == "__main__":
    main()

