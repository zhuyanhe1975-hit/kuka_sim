# T3.3 串级 PD/PID 回放评估报告

- 运行环境：conda `nerd_py310`
- PID 参数来源：`identified_pd_from_raw.json`
- 原始数据目录：`/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data`
- 切分策略：sorted_files_tail_as_test（test=3）

## 测试集总体指标
- avg R2: 0.606322
- avg NRMSE: 0.519077
- tau_fb 路径一致性 max|tau_fb_meas-(tau_meas-tau_ff)|: 2.092832e+01

## 每轴测试指标（跨测试文件平均）
- J1: R2=0.396742, NRMSE=0.772725
- J2: R2=0.983208, NRMSE=0.129369
- J3: R2=0.924253, NRMSE=0.271424
- J4: R2=0.102586, NRMSE=0.946858
- J5: R2=0.247786, NRMSE=0.866170
- J6: R2=0.983356, NRMSE=0.127917

## 阶段结论（T3.3）
- [x] 已复现 PD 路径 `tau_fb = Kp*e + Kd*edot (+Ki*int(e)+bias)`
- [x] 使用 `tau_fb` 对比路径，并校验 `tau_fb ≈ tau_meas - tau_ff`
- [x] 输出测试轨迹每轴误差汇总

- 明细 JSON：`/home/yhzhu/Industrial Robot/kuka/reports/t3_3_pid_replay_summary.json`
