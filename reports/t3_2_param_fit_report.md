# T3.2 参数辨识报告（最小流水线）

- 运行环境：conda `nerd_py310`
- 配置：`/home/yhzhu/Industrial Robot/kuka/configs/fit_params_t3_2.json`
- 原始数据目录：`/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data`

## 采样与复现
- 随机种子：20260220
- 总步数：1090572
- 参与拟合步数：3000

## 分阶段拟合
- Stage1 摩擦：{'applied': True, 'fit_tau_c_mask': [True, True, True, True, True, True], 'fit_b_viscous_mask': [True, True, True, True, True, True], 'use_low_acc_filter': True, 'abs_qddot_max': 0.8}
- Stage2 反射惯量：{'applied': True, 'fit_motor_inertia_mask': [True, True, True, True, True, True]}

## 指标（joint-side）
- 拟合前 RMSE：768.617517
- 拟合后 RMSE：734.441980
- 观测层后 RMSE：227.114000
- 拟合前加权RMSE：813.170397
- 拟合后加权RMSE：779.471457
- 观测层后加权RMSE：243.305717

## 分段目标与观测层
- 目标分段加权：{'enabled': True, 'segment_counts': {'static': 4063, 'dynamic': 569, 'transition': 13368}, 'thresholds': {'static_abs_qdot_max': 0.03, 'static_abs_qddot_max': 0.1, 'dynamic_abs_qddot_min': 1.0}, 'weights_cfg': {'static_weight': 2.5, 'dynamic_weight': 2.0, 'transition_weight': 1.0}}
- 观测层启用：True
- 观测层参数（scale/bias/delay）：{'scale': [1.0129529917349318, 0.9703118031778887, 1.07227104040456, 0.9927571284270567, 0.9360480026782315, 0.9985810397493443], 'bias_nm': [-8.207027634666648, -1159.8832602724156, -1332.4221825021723, -8.048971892706923, -112.29159341215954, 2.0454178039154347], 'delay_steps': [0, 0, 0, 0, 0, 0]}

## 输出
- 参数快照：`params/identified_params_t3_2.json`
- 本报告：`reports/t3_2_param_fit_report.md`
