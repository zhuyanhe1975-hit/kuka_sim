# T2.3 摩擦模型检查报告

- 运行环境：conda `nerd_py310`

## 核心模型
- 默认核心：`tau_f = tau_c * tanh(s*qdot) + b*qdot`
- 可选扩展：Stribeck（默认关闭，按开关启用）

## 指标
- 分量和总量一致性误差（max abs）：0.000000000000e+00
- Stribeck 关闭时范数：0.000000000000e+00
- Stribeck 开启时范数：2.862241527682e+00

## 结论
- 可分离分量诊断输出：PASS
- 默认不启用 Stribeck：PASS
- Stribeck 接口可用：PASS
