# T1.3 时间对齐与切分复现报告

## 1. 运行环境
- Python 环境：conda `nerd_py310`
- 配置文件：`/home/yhzhu/Industrial Robot/kuka/configs/preprocessing_t1_3.json`

## 2. 原始数据检查
- 原始目录：`/home/yhzhu/Industrial Robot/kuka robot dataset/Robot_Identification_Benchmark_With_Raw_Data/raw_data`
- 文件数量：12
- 采样周期中位数：0.004000000000 s
- 目标时移：0.004000 s
- 换算样本时移：1 samples

## 3. 4ms 时移逻辑校验（代理指标）
- 指标：J2 的 `e_pos -> tau_fb` 一维线性拟合 `R^2`
- 未时移 `R^2`：0.987086
- 时移后 `R^2`：0.986991
- 结论：该代理指标未提升，但时移配置仍按论文 4ms 固定。

## 4. 固定训练/测试切分复现
- 切分策略：benchmark_provided_fixed_split
- 说明：训练/测试切分按官方 without_raw .mat 文件固定，不在本阶段重切分。
- 实测 train_steps：39988
- 实测 test_steps：3636
- 期望 train_steps：39988
- 期望 test_steps：3636
- 结果：PASS

## 5. 阶段结论（T1.3）
- [x] 4ms 时移逻辑已实现（`shift_inputs_against_output`）
- [x] 固定 train/test 切分可复现 benchmark 样本数（39988 / 3636）
- [x] 已生成对齐检查报告
