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
- pure physics 平均 NRMSE: 1.267858
- physics+residual 平均 NRMSE: 0.431914
- 平均 R2: 0.807826
- 平均 NRMSE: 0.431914
- 预处理配置：`/home/yhzhu/Industrial Robot/kuka/configs/preprocess_noobs.json`
- 复现签名：`{'preprocess_config_sha256': '8a53f5b146b23ea2e63cc0cabee2592a01631f7cd9575a065acad3c2372b3e56', 'param_snapshot_sha256': 'a443e00ff8905c0d8d53208e6658d5c6db0bd48a7e93d34566e79598ef598d94', 'test_files_sha256': '7df4a9779376afdbde1b4032c267093608f17716374b2117da0891986f33512a', 'residual_model_sha256': '31b95ff55ee16ecdd7aa91630daec53ac8e1bffb38911004cec957cb9dec4bae'}`
- 每轴：
  - J1: R2=0.902076, NRMSE=0.312928
  - J2: R2=0.782983, NRMSE=0.465851
  - J3: R2=0.840952, NRMSE=0.398809
  - J4: R2=0.856051, NRMSE=0.379406
  - J5: R2=0.735433, NRMSE=0.514361
  - J6: R2=0.729463, NRMSE=0.520131
- 分段平均 NRMSE：
  - static: 0.8925492561205784
  - low_speed: 0.2551606054768059
  - dynamic: 0.21364703812737665
  - transition: 0.15844408177394553

- 机器可读：`/home/yhzhu/Industrial Robot/kuka/reports/engineering_1_0_metrics_noobs.json`
