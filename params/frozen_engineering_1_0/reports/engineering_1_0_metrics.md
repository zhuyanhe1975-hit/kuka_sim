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
- 平均 R2: -1.360875
- 平均 NRMSE: 1.440407
- 每轴：
  - J1: R2=-0.206479, NRMSE=1.098398
  - J2: R2=-2.327742, NRMSE=1.824210
  - J3: R2=-4.958177, NRMSE=2.440938
  - J4: R2=0.072421, NRMSE=0.963109
  - J5: R2=-0.786362, NRMSE=1.336549
  - J6: R2=0.041087, NRMSE=0.979241

- 机器可读：`/home/yhzhu/Industrial Robot/kuka/reports/engineering_1_0_metrics.json`
