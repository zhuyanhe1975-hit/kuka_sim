# T4.1 验证测试套件报告

- 运行环境：conda `nerd_py310`
- 原始数据目录：`/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data`
- 参数快照：`/home/yhzhu/Industrial Robot/kuka/params/identified_params_t3_2_noobs.json`
- 总体状态：**PASS**

## 1) 逆扭矩验证
- RMSE (motor-side Nm): 6.699456
- NRMSE (motor-side): 1.437176
- 样本数：500

## 2) 零速度重力测试
- max abs err (Nm): 0.000000000000e+00
- tolerance: 1.0e-06
- status: PASS

## 3) 能量一致性测试
- mean abs err: 71.065934
- p95 abs err: 193.136312
- status: PASS

## 4) M(q) 对称性测试
- max abs err: 0.000000000000e+00
- tolerance: 1.0e-06
- status: PASS

- 机器可读报告：`/home/yhzhu/Industrial Robot/kuka/reports/t4_1_validation_noobs.json`
