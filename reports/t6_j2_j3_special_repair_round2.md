# T6 J2/J3 专项修复 Round2（noobs）

日期：2026-02-21  
环境：conda `nerd_py310`

## 1. 目标
- 在不引入 observation layer 的前提下，继续降低 J2/J3 误差。
- 保持纯物理参数路径（HWC/摩擦/反射惯量）可复现。

## 2. 本轮改动
- `kr300_param_fit.py`
  - `stage2_reflected_inertia` 新增 `fit_b_viscous` 关节掩码（避免动态段误改所有关节）。
  - 新增 `post_fine_tune` 配置项，允许对少量物理参数做固定比例后调（可复现）。
- `configs/fit_params_hwc_friction_focus_noobs.json`
  - J2/J3 动态段拟合保持开启。
  - 新增 `post_fine_tune`：
    - J2 反射惯量缩放 `0.5`
    - J3 库仑摩擦缩放 `0.6`
    - J3 静摩擦缩放 `0.8`

## 3. 指标结果
来自 `reports/xml_vs_real_inverse_dynamics_noobs.json`：
- `avg NRMSE`: **1.274529 -> 1.267858**（改善约 0.52%）
- 每轴 NRMSE：
  - J1: 1.0396
  - J2: 1.6463
  - J3: 1.7120
  - J4: 0.9572
  - J5: 1.2730
  - J6: 0.9789

失败段前列（仍需重点处理）：
- J2 dynamic
- J3 static / low_speed

## 4. 结论
- Round2 取得小幅但稳定改进，并保持 T4.1 `PASS`。
- J2/J3 仍是主要瓶颈，尤其 J2 dynamic。下一轮建议在 J2 dynamic 段加入更强的段内物理约束（HWC 与反射惯量解耦）并扩大静态覆盖采样。
