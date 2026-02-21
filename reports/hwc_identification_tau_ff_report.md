# HWC（J2）辨识报告（基于 tau_ref_ff）

- 运行环境：conda `nerd_py310`
- 配置：`configs/fit_hwc_tau_ff_stable.json`
- 重力模型：`/home/yhzhu/Industrial Robot/kuka/kr300_r2500_ultra_identified.xml`

## 目标定义
- `tau_ff_j2 = drivetrain(tau_ref_ff)_j2`
- 拟合目标：`tau_hwc ≈ tau_ff_j2 - g_j2`（静态段）

## 物理与量级约束
- 几何固定：D=0.700000, k=0.200000, l=0.500000
- 量级约束比值区间：[0.550, 1.350]（|tau_hwc|/|g_j2|）

## 指标
- 静态样本数：457493/1090572
- RMSE 拟合前：474.452226
- RMSE 拟合后：144.824305
- ratio(median) 前：0.581095
- ratio(median) 后：1.093621

## 辨识结果
- alpha: 13498.4871
- beta: 3.33377229
- q2_offset(rad): 0.193132366

- 结果 JSON：`params/identified_hwc_tau_ff.json`
