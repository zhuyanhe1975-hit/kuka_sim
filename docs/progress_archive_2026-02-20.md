# KR300 阶段归档（截至 2026-02-20）

本文档归档当前阶段的关键认识、已完成产物和后续主线切换点。

## 1. 已完成主线任务
- M1 全部完成：`T1.1`、`T1.2`、`T1.3`
- M2 全部完成：`T2.1`、`T2.2`、`T2.3`、`T2.4`、`T2.5`
- M3 已完成：`T3.1`、`T3.2`、`T3.3`

对应报告文件：
- `reports/t1_3_alignment_report.md`
- `reports/t2_1_rbd_report.md`
- `reports/t2_2_drivetrain_report.md`
- `reports/t2_3_friction_report.md`
- `reports/t2_4_payload_report.md`
- `reports/t2_5_hwc_report.md`
- `reports/t3_1_inverse_dynamics_report.md`
- `reports/t3_2_param_fit_report.md`
- `reports/t3_3_pid_replay_report.md`
- `reports/pd_identification_report.md`

## 2. 关于反馈扭矩与辨识的关键认识

### 2.1 `tau_fb_meas` 的使用结论
- 串级参数辨识应直接使用 `tau_fb_meas`。
- 论文公式 13 对应 PD 结构（无积分项）：
  - `tau_M = tau_FF + P(qR-q) + D(qdotR-qdot)`
- 因此主线参数辨识已收敛为 **PD-only**（无 Ki）。

### 2.2 关于 `tau_meas = tau_ref_ff + tau_fb_meas`
- 对 raw 数据做了全量核验，结论是：
  - 该关系 **不是严格恒等**。
  - 存在显著残差，不能当作严格分解关系直接使用。
- 但三者在定义层面存在关联，可用于一致性诊断。

### 2.3 关于错误分支（v3）
- 曾尝试在 `tau_fb_meas` 上先扣除 J2 静态位姿项再做 PID（v3）。
- 该思路与当前反馈通道定义不一致，且指标变差。
- 已删除 v3 相关文件，避免后续混淆。

## 3. 当前有效参数辨识基线（PD）
- 配置：`configs/pd_identification.json`
- 脚本：`identify_pd.py`
- 参数文件：`identified_pd.json`
- 报告：`reports/pd_identification_report.md`

总体指标（测试集，按关节平均）：
- Test R2: `0.607729`
- Test NRMSE: `0.519047`

## 4. 现有实现资产（可直接复用）
- 刚体层：`kr300_rigid_body_dynamics.py`
- 传动层：`kr300_drive_train.py`
- 摩擦层：`kr300_friction.py`
- 载荷层：`kr300_payload.py`
- HWC：`kr300_hwc.py`
- 逆动力学聚合：`kr300_inverse_dynamics.py`
- 参数辨识流水线：`kr300_param_fit.py`
- 控制回放：`kr300_pid_replay.py`

## 5. 回到主线开发的起点
- 下一步进入 `T4.1 验证测试套件`：
  - 逆扭矩验证
  - 零速度重力测试
  - 能量一致性测试
  - `M(q)` 对称性测试
  - 报告自动化输出
