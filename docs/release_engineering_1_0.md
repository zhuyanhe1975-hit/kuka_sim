# KR300 Engineering 1.0 发布说明

发布日期：2026-02-20  
运行环境：conda `nerd_py310`

## 1. 发布范围
- 工程主线已完成：
  - M1 基础能力
  - M2 四层核心模型
  - M3 逆动力学聚合与参数辨识/回放
  - M4.1 验证测试套件
  - M4.2 基准指标报告
  - M4.3 CLI 入口
  - M4.4 冻结包

## 2. 冻结参数与报告
冻结目录：`params/frozen_engineering_1_0`

包含：
- `params/frozen_engineering_1_0/identified_pd.json`
- `params/frozen_engineering_1_0/identified_params_t3_2.json`
- `params/frozen_engineering_1_0/configs/pd_identification.json`
- `params/frozen_engineering_1_0/configs/fit_params_t3_2.json`
- `params/frozen_engineering_1_0/reports/t4_1_validation_report.md`
- `params/frozen_engineering_1_0/reports/t4_1_validation_report.json`
- `params/frozen_engineering_1_0/reports/engineering_1_0_metrics.md`
- `params/frozen_engineering_1_0/reports/engineering_1_0_metrics.json`
- `params/frozen_engineering_1_0/manifest.json`（文件校验摘要）

## 3. CLI 入口
统一入口：`kr300_cli.py`

### 参数拟合
```bash
conda run -n nerd_py310 python kr300_cli.py fit_params
```

### 逆动力学验证
```bash
conda run -n nerd_py310 python kr300_cli.py run_id
```

### 指标报告
```bash
conda run -n nerd_py310 python kr300_cli.py eval_model
```

## 4. 可复现性结论
- 已验证同配置与固定随机种子下的参数快照可复现。
- 验证套件（T4.1）总体状态为 `PASS`。
- 基准指标报告（T4.2）已产出机器可读 + 人工可读版本。

## 5. 已知工程说明
- `tau_fb_meas` 作为反馈辨识主信号。
- `tau_meas - tau_ref_ff` 仅用于一致性校验，不作为严格恒等分解。
- PD 主线采用论文公式 13 对应结构（无积分项）。

## 6. noobs 主线更新（当前默认）
- 已彻底移除 observation layer（训练、推理、评测、可视化）。
- 逆动力学只保留纯物理层：刚体 + 传动 + 摩擦 + HWC + 载荷。
- 新主线默认文件：
  - 配置：`configs/fit_params_t3_2_noobs.json`
  - 参数：`params/identified_params_t3_2_noobs.json`
  - 报告：`reports/t4_1_validation_noobs.*`、`reports/engineering_1_0_metrics_noobs.*`、`reports/xml_vs_real_inverse_dynamics_noobs.*`

## 7. noobs 提升流水线（清洗 + 分段）
- 统一清洗配置：`configs/preprocess_noobs.json`
- 共享清洗实现：`kr300_preprocess.py`
- 清洗质量门禁：
  - `scripts/build_preprocess_quality_noobs.py`
  - `reports/preprocess_quality_noobs.md`
  - `reports/preprocess_quality_noobs.json`
- 分段辨识主线（静态 -> 低速 -> 动态）：
  - `kr300_param_fit.py`
  - `params/stage_fit_static.json`
  - `params/stage_fit_low_speed.json`
  - `params/stage_fit_dynamic.json`
- noobs 评测增强：
  - `scripts/eval_identified_xml_vs_real.py` 输出每轴分段指标与失败段排名。
  - `t4_2_build_metrics_report.py` 输出分段 NRMSE 与复现签名。
  - `scripts/plot_real_vs_model_curves.py` 默认使用共享清洗配置。

## 8. 物理主干 + Transformer 残差（Raw 优先）
- 新增模块：
  - `kr300_residual_model.py`
  - `kr300_residual_dataset.py`
  - `kr300_residual_train.py`
  - `kr300_residual_infer.py`
  - `configs/residual_noobs_transformer.json`
- 逆动力学聚合器支持 `tau_total_output = tau_phys + delta_tau_residual`，并保留 pure physics 回退。
- CLI 新增：
  - `train_residual`
  - `eval_residual`
