# T6 J2/J3 专项修复报告（noobs）

日期：2026-02-21  
环境：conda `nerd_py310`

## 1. 本轮改动
- `kr300_param_fit.py`
  - 拟合阶段新增 `stage0_hwc_j2_static`：在静态段先辨识 `hwc_gain_j2`。
  - 拟合时默认加载 `params/identified_hwc_tau_ff.json` 的等效 HWC 参数（不再使用占位 HWC）。
  - 摩擦与反射惯量增加硬边界（`param_bounds`），避免负粘性/发散惯量。
  - 输出快照新增 `hwc_gain_j2` 与 `stage0_hwc_j2_static` 信息。
- `kr300_inverse_dynamics.py`
  - 支持从参数快照读取 `hwc_gain_j2`，并在 J2 HWC 分量上应用。
- `configs/fit_params_t3_2_noobs.json`
  - 新增 `hwc_equivalent_json`、`stage0_hwc_j2_static`、`param_bounds`。
  - 调整拟合掩码为 J2/J3 优先，J3 动态段单独放开反射惯量。
- `configs/fit_params_hwc_friction_focus_noobs.json`
  - 同步新增 `hwc_equivalent_json`、`stage0_hwc_j2_static`、`param_bounds`。

## 2. 产物
- 参数快照：`params/identified_params_t3_2_noobs.json`
- 报告：
  - `reports/xml_vs_real_inverse_dynamics_noobs.md`
  - `reports/engineering_1_0_metrics_noobs.md`
  - `reports/t4_1_validation_noobs.md`

## 3. 关键参数（本轮结果）
- `hwc_gain_j2 = 0.7`（命中下边界）
- `b_viscous` 全部为非负（已消除负值）
- `J_ref(J3)` 在边界内更新，其他轴保持基线为主

## 4. 指标变化（重点看 noobs 逆动力学）
来自 `reports/xml_vs_real_inverse_dynamics_noobs.json`：
- `avg NRMSE`：**1.200837 -> 1.167879**（下降约 2.74%）
- 每轴 NRMSE：
  - J1: 0.6523
  - J2: 2.2486
  - J3: 1.7604
  - J4: 0.6818
  - J5: 1.1344
  - J6: 0.5297

失败段排名仍集中在：
- J2 dynamic（NRMSE 3.6389）
- J2 transition/low_speed/static
- J3 low_speed/static

## 5. 结论
- 本轮修复已把流程从“可能发散”拉回“可控收敛”，并取得小幅稳定提升。
- 当前主瓶颈仍是 J2（尤其 dynamic 段），其次 J3 低速/静态段。
- 下一轮应继续在 J2 动态段做结构化约束（HWC 与摩擦进一步解耦），并增强 J3 低速段 Stribeck 可辨识性。
