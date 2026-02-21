# T3.2 参数辨识报告（分段 noobs 流水线）

- 运行环境：conda `nerd_py310`
- 配置：`configs/fit_params_hwc_friction_focus_noobs.json`
- 预处理配置：`/home/yhzhu/Industrial Robot/kuka/configs/preprocess_noobs.json`
- 原始数据目录：`/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data`

## 采样与复现
- 随机种子：20260220
- 总步数：1090572
- 参与拟合步数：3000
- 配置哈希：`d9a3ede4860479d88c860445a57ae779a7856112818d5f77f9ece447aae07ee0`
- 预处理哈希：`8a53f5b146b23ea2e63cc0cabee2592a01631f7cd9575a065acad3c2372b3e56`
- 切分哈希：`31d5a9a0b077899e4824594eb610ab58c88f64d6a1378677c201ad22977ef28f`

## 分阶段拟合（静态->低速->动态）
- static：{'applied': True, 'fit_tau_c_mask': [False, True, True, False, False, False]}
- low_speed：{'applied': True, 'fit_tau_static_mask': [False, True, True, False, False, False]}
- dynamic：{'applied': True, 'fit_b_viscous_mask': [False, True, True, False, False, False], 'fit_motor_inertia_mask': [False, True, True, False, False, False]}
- hwc_gain_j2：0.300000

## 指标（joint-side）
- 拟合前 RMSE：481.278265
- 拟合后 RMSE：427.273016
- 拟合前加权RMSE：517.384827
- 拟合后加权RMSE：461.220518

## 分段指标
- static：{'num_samples': 4368, 'rmse_before': 524.281592342865, 'rmse_after': 514.9394839099307}
- low_speed：{'num_samples': 5939, 'rmse_before': 420.78305933176546, 'rmse_after': 394.20119313780805}
- dynamic：{'num_samples': 340, 'rmse_before': 1427.6599797112212, 'rmse_after': 893.8827336214996}
- transition：{'num_samples': 7353, 'rmse_before': 408.0214212553928, 'rmse_after': 356.27540934531754}

## 预处理滤波
- 预处理摘要：{'version': 'preprocess_noobs_v1', 'enabled': True, 'fs_hz': 10.0, 'cutoff_hz': 2.0, 'order': 4, 'filter_q': False, 'filter_qdot': True, 'filter_tau_meas': True, 'qddot_from_filtered_qdot': True, 'outlier_clip_sigma': 6.0, 'repair_nan': True, 'nan_repaired_qdot': 0, 'nan_repaired_tau': 0, 'outliers_clipped_qdot': 24, 'outliers_clipped_tau': 0, 'dt_seconds_used': 0.0039999999999054126}

## 输出
- 参数快照：`params/identified_params_hwc_friction_focus_noobs.json`
- 阶段快照：
  - `params/stage_fit_static.json`
  - `params/stage_fit_low_speed.json`
  - `params/stage_fit_dynamic.json`
- 本报告：`reports/param_fit_hwc_friction_focus_noobs_report.md`
