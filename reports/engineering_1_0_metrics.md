# Engineering 1.0 基准指标报告

## 评估设置
- 模式1：PD 反馈回放（prediction）
- 模式2：逆动力学回放（prediction）
- 单位：扭矩 Nm
- 数据切分：`sorted_files_tail_as_test`（3 个测试文件）
- 是否使用 raw-only 字段：**是**
- 使用字段：`q_se_meas`, `q_mot_meas`, `qd_se_meas`, `qd_mot_meas`, `tau_meas`, `tau_fb_meas`

## 指标定义
- 每轴与全轴平均均报告 `R^2` 与 `NRMSE`。

## A. PD 反馈回放（target = tau_fb_meas）
- 平均 R2: 0.607729
- 平均 NRMSE: 0.519047
- 每轴：
  - J1: R2=0.390364, NRMSE=0.780792
  - J2: R2=0.983379, NRMSE=0.128922
  - J3: R2=0.926515, NRMSE=0.271082
  - J4: R2=0.105578, NRMSE=0.945739
  - J5: R2=0.256250, NRMSE=0.862410
  - J6: R2=0.984290, NRMSE=0.125339

## B. 逆动力学回放（target = tau_meas）
- 平均 R2: 0.591665
- 平均 NRMSE: 0.623983
- 每轴：
  - J1: R2=0.777959, NRMSE=0.471212
  - J2: R2=0.316161, NRMSE=0.826945
  - J3: R2=0.465362, NRMSE=0.731190
  - J4: R2=0.694804, NRMSE=0.552445
  - J5: R2=0.507800, NRMSE=0.701569
  - J6: R2=0.787906, NRMSE=0.460536

- 机器可读：`/home/yhzhu/Industrial Robot/kuka/reports/engineering_1_0_metrics.json`
