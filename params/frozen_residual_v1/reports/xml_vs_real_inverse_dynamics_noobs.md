# XML 与真机逆动力学数据对比（当前 identified 版）

- XML: `/home/yhzhu/Industrial Robot/kuka/kr300_r2500_ultra_identified.xml`
- 参数快照: `/home/yhzhu/Industrial Robot/kuka/params/identified_params_hwc_friction_focus_noobs.json`
- 预处理配置: `/home/yhzhu/Industrial Robot/kuka/configs/preprocess_noobs.json`
- 测试文件: `recording_2021_12_15_22H_41M.mat, recording_2021_12_15_22H_50M.mat, recording_2021_12_15_22H_58M.mat`
- 复现签名: `{'preprocess_config_sha256': '8a53f5b146b23ea2e63cc0cabee2592a01631f7cd9575a065acad3c2372b3e56', 'param_snapshot_sha256': 'a443e00ff8905c0d8d53208e6658d5c6db0bd48a7e93d34566e79598ef598d94', 'test_files_sha256': '7df4a9779376afdbde1b4032c267093608f17716374b2117da0891986f33512a', 'residual_model_sha256': '31b95ff55ee16ecdd7aa91630daec53ac8e1bffb38911004cec957cb9dec4bae'}`

## A) 目标 tau_meas（motor）
- pure physics avg NRMSE: 1.267858
- physics+residual avg NRMSE: 0.431914
- avg R2: 0.807826
- avg RMSE: 0.925699
- avg NRMSE: 0.431914

### A.1 分段指标（tau_meas）
- static: avg NRMSE=0.8925492561205784, avg R2=0.1756930506930888, num_samples_total=386392
- low_speed: avg NRMSE=0.2551606054768059, avg R2=0.9312654556933445, num_samples_total=540372
- dynamic: avg NRMSE=0.21364703812737665, avg R2=0.9519680804877622, num_samples_total=29736
- transition: avg NRMSE=0.15844408177394553, avg R2=0.9735650657310148, num_samples_total=679358

### A.2 失败段排名（按 NRMSE）
- static / J4: NRMSE=1.094121, samples=51714
- static / J6: NRMSE=1.055832, samples=47477
- static / J5: NRMSE=0.968865, samples=60731
- static / J1: NRMSE=0.878044, samples=65134
- static / J3: NRMSE=0.707744, samples=63751
- static / J2: NRMSE=0.650688, samples=97585
- low_speed / J6: NRMSE=0.379327, samples=59499
- dynamic / J4: NRMSE=0.281753, samples=35
- low_speed / J5: NRMSE=0.265047, samples=88162
- low_speed / J4: NRMSE=0.243345, samples=66039
- dynamic / J6: NRMSE=0.239750, samples=86
- low_speed / J2: NRMSE=0.236948, samples=123074

## B) 目标 tau_ref_ff（motor），模型口径 = rigid + reflected + hwc + payload
- avg R2: -3.839373
- avg RMSE: 2.772472
- avg NRMSE: 1.934519

## C) 目标 tau_ref_ff（motor），模型口径 = rigid + hwc + payload（不含 reflected）
- avg R2: -3.511645
- avg RMSE: 2.678428
- avg NRMSE: 1.818872

- 机器可读: `/home/yhzhu/Industrial Robot/kuka/reports/xml_vs_real_inverse_dynamics_noobs.json`
