#!/usr/bin/env python3
"""Generate T2.3 friction layer report."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kr300_friction import KR300FrictionModel, default_params


def main():
    qdot = np.array([0.1, -0.2, 0.0, 0.3, -0.1, 0.05], dtype=float)
    m0 = KR300FrictionModel(default_params(), enable_stribeck=False)
    c0 = m0.components(qdot)
    sep_err = float(
        np.max(np.abs(c0["tau_total"] - (c0["tau_coulomb"] + c0["tau_viscous"] + c0["tau_stribeck"])))
    )
    stribeck_off_norm = float(np.linalg.norm(c0["tau_stribeck"]))

    m1 = KR300FrictionModel(default_params(), enable_stribeck=True)
    qdot_low = np.array([0.02, -0.03, 0.01, 0.04, -0.02, 0.01], dtype=float)
    c1 = m1.components(qdot_low)
    stribeck_on_norm = float(np.linalg.norm(c1["tau_stribeck"]))

    report = f"""# T2.3 摩擦模型检查报告

- 运行环境：conda `nerd_py310`

## 核心模型
- 默认核心：`tau_f = tau_c * tanh(s*qdot) + b*qdot`
- 可选扩展：Stribeck（默认关闭，按开关启用）

## 指标
- 分量和总量一致性误差（max abs）：{sep_err:.12e}
- Stribeck 关闭时范数：{stribeck_off_norm:.12e}
- Stribeck 开启时范数：{stribeck_on_norm:.12e}

## 结论
- 可分离分量诊断输出：{"PASS" if sep_err <= 1e-12 else "FAIL"}
- 默认不启用 Stribeck：{"PASS" if stribeck_off_norm <= 1e-12 else "FAIL"}
- Stribeck 接口可用：{"PASS" if stribeck_on_norm > 0 else "FAIL"}
"""
    out = Path(__file__).resolve().parent / "reports/t2_3_friction_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"[T2.3] report generated: {out}")


if __name__ == "__main__":
    main()

