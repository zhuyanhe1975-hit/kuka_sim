# T6 J2/J3 专项修复 Round3（J2 dynamic 解耦）

日期：2026-02-21  
环境：conda `nerd_py310`

## 1. 本轮目标
- 在 noobs 主线上做 J2 dynamic 专项：解耦 `hwc_gain_j2 / J_ref2 / b2`。
- 其余关节保持受控更新，避免互相吞误差。

## 2. 实现
- `kr300_param_fit.py`
  - 新增 `stage3_j2_dynamic_refine`（可选阶段）。
  - 在 J2 dynamic 子集上做加权最小二乘联合拟合：
    - `hwc_gain_j2`
    - `J_ref2`（joint-side）
    - `b2_viscous`
  - 带强边界与混合更新（blend）。
- `configs/fit_params_hwc_friction_focus_noobs.json`
  - 新增 `stage3_j2_dynamic_refine` 配置与边界。

## 3. 结果
`reports/xml_vs_real_inverse_dynamics_noobs.json`：
- avg NRMSE：`1.267858 -> 1.270402`（本轮略降级）
- J2 NRMSE：`1.6463 -> 1.6616`（略升）
- 失败段首位仍为 J2 dynamic，但其分段 NRMSE 从 `2.2125` 到 `2.1991`（小幅下降）。

## 4. 关键参数状态
- `hwc_gain_j2 = 0.3511`
- `J_ref2_joint_side` 命中下边界 `10.0`
- `b2_viscous = 793.32`

## 5. 结论
- J2 dynamic 专项子阶段有效压低了“最差段”一点，但牺牲了全局平均指标。
- 当前最优主线仍是 Round2（avg NRMSE=1.267858）。
