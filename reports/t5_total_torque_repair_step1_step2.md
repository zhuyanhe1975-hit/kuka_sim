# T5 总扭矩逆动力学修复（Step1+Step2）阶段报告

## 范围
- Step1：分段辨识目标（静态/动态/过渡段加权）
- Step2：观测层修正（每轴 `scale + bias + delay`）

## 代码与配置变更
- `kr300_param_fit.py`
  - 新增分段权重目标构建与加权最小二乘。
  - 新增观测层拟合（`a,b,delay`）并写入参数快照。
- `configs/fit_params_t3_2.json`
  - 新增 `target_weighting` 与 `observation_layer` 配置段。
- `kr300_inverse_dynamics.py`
  - 支持从 `params/identified_params_t3_2.json` 载入辨识参数。
  - 支持批量应用观测层并映射到 `joint/motor` 侧输出。
- `t4_2_build_metrics_report.py`
  - 逆动力学评估切换为“辨识参数+观测层”链路。
- `validate_t4_1.py`
  - 逆扭矩验证切换为“辨识参数+观测层”链路。

## 阶段结果（来自当前运行）
- 参数辨识：`params/identified_params_t3_2.json`
  - `rmse_joint_before_fit`: `555.101`
  - `rmse_joint_after_fit`: `497.830`
  - `rmse_joint_after_obs_layer`: `214.470`
  - `weighted_rmse_joint_before_fit`: `590.076`
  - `weighted_rmse_joint_after_fit`: `533.124`
  - `weighted_rmse_joint_after_obs_layer`: `236.540`

- 逆动力学基准：`reports/engineering_1_0_metrics.json`
  - `avg_r2`: `0.5917`
  - `avg_nrmse`: `0.6240`
  - 薄弱轴：`J2/J3/J5`（其中 J2 仍最差）

- 验证套件：`reports/t4_1_validation_report.json`
  - `inverse_torque_validation.nrmse_motor_side`: `0.3741`
  - `overall_status`: `PASS`

## 结论
- Step1+Step2 已生效并显著降低总扭矩拟合误差。
- 目前系统性短板仍集中在 J2（其次 J3/J5），后续应优先做：
  - J2 定向建模（HWC/重力/传动方向性效率）；
  - 高动态段加速度与时延联合校准。
