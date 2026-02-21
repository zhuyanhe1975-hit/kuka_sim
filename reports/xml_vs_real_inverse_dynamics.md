# XML 与真机逆动力学数据对比（当前 identified 版）

- XML: `/home/yhzhu/Industrial Robot/kuka/kr300_r2500_ultra_identified.xml`
- 参数快照: `/home/yhzhu/Industrial Robot/kuka/params/identified_params_hwc_friction_focus.json`
- 测试文件: `recording_2021_12_15_22H_41M.mat, recording_2021_12_15_22H_50M.mat, recording_2021_12_15_22H_58M.mat`

## A) 目标 tau_meas（motor）
- avg R2: 0.515850
- avg RMSE: 1.619441
- avg NRMSE: 0.677393

## B) 目标 tau_ref_ff（motor），模型口径 = rigid + reflected + hwc + payload
- avg R2: -3.011011
- avg RMSE: 2.386722
- avg NRMSE: 1.832424

## C) 目标 tau_ref_ff（motor），模型口径 = rigid + hwc + payload（不含 reflected）
- avg R2: -1.614239
- avg RMSE: 1.944730
- avg NRMSE: 1.473485

- 机器可读: `/home/yhzhu/Industrial Robot/kuka/reports/xml_vs_real_inverse_dynamics.json`
