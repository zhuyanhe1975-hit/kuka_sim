# T3.2 参数辨识报告（最小流水线）

- 运行环境：conda `nerd_py310`
- 配置：`configs/fit_params_hwc_friction_focus.json`
- 原始数据目录：`/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data`

## 采样与复现
- 随机种子：20260220
- 总步数：1090572
- 参与拟合步数：3000

## 分阶段拟合
- Stage1 摩擦：{'applied': True, 'fit_tau_c_mask': [True, True, True, True, True, True], 'fit_b_viscous_mask': [True, True, True, True, True, True], 'use_low_acc_filter': True, 'abs_qddot_max': 0.8}
- Stage2 反射惯量：{'applied': False}

## 指标（joint-side）
- 拟合前 RMSE：475.747388
- 拟合后 RMSE：437.663456
- 观测层后 RMSE：241.252694
- 拟合前加权RMSE：506.137610
- 拟合后加权RMSE：474.391321
- 观测层后加权RMSE：263.053944

## 分段目标与观测层
- 目标分段加权：{'enabled': True, 'segment_counts': {'static': 4063, 'dynamic': 569, 'transition': 13368}, 'thresholds': {'static_abs_qdot_max': 0.03, 'static_abs_qddot_max': 0.1, 'dynamic_abs_qddot_min': 1.0}, 'weights_cfg': {'static_weight': 2.5, 'dynamic_weight': 2.0, 'transition_weight': 1.0}}
- 观测层启用：True
- 观测层参数（scale/bias/delay）：{'scale': [0.5921345025499462, 0.15336355785052577, 0.8834903699220384, 1.0282213142385819, 1.0602006152929888, 0.9976674882877546], 'bias_nm': [-10.326806750809707, -799.6359046480204, -763.6531064747456, -11.636773770249778, -93.804572203843, 2.007342238511951], 'delay_steps': [0, 0, 0, 0, 0, 0]}

## 输出
- 参数快照：`params/identified_params_hwc_friction_focus.json`
- 本报告：`reports/param_fit_hwc_friction_focus_report.md`
