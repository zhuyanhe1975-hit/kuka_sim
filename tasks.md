# KR300 工程 1.0 任务清单

目的：面向工程级 KR300 动力学栈的核心功能执行清单。  
范围：仅包含 1.0 必需能力（不含高级扩展特性）。

## 使用方式
- 只有在验收标准满足时，才把 `[ ]` 改为 `[x]`。
- 除非任务明确可并行，否则按顺序执行。
- 全程使用单位 `m, kg, rad, Nm, s`，并在所有物理接口中标注 `motor-side` / `joint-side`。

## 里程碑 M1：基础能力

### T1.1 建模约定冻结
- 状态： [x]
- 优先级：P0
- 产出：
  - `docs/modeling_conventions.md`
- 验收标准：
  - 定义 world/base/joint 坐标系约定。
  - 定义关节顺序 `J1 -> J6`。
  - 定义重力 `[0, 0, -9.81]`。
  - 定义所有扭矩/速度/角度信号的侧别约定（`motor` vs `joint`）。

### T1.2 统一数据接口
- 状态： [x]
- 优先级：P0
- 依赖：T1.1
- 产出：
  - `docs/data_contract.md`
  - 标准化张量/数组加载模块
- 验收标准：
  - 原始字段映射到统一命名。
  - 提供标准输出：`q, qdot, qddot, tau, tau_ff, tau_fb, time`。
  - `deg->rad` 转换路径有文档且有测试覆盖。

### T1.3 时间对齐与切分可复现
- 状态： [x]
- 优先级：P0
- 依赖：T1.2
- 产出：
  - 可复现的预处理配置（固定 train/test）
- 验收标准：
  - 逆任务 4 ms 时移逻辑已实现。
  - 确定性 train/test 切分可复现 benchmark 样本数。
  - 生成对齐检查报告。

## 里程碑 M2：四层核心模型

### T2.1 第 1 层 刚体动力学
- 状态： [x]
- 优先级：P0
- 依赖：T1.1, T1.2
- 产出：
  - `M(q), C(q,qdot), g(q)` 模块
- 验收标准：
  - 同时提供批处理 API 和单样本 API。
  - `M(q)` 数值对称性测试在容差内通过。
  - 零速度重力 sanity case 端到端跑通。

### T2.2 第 2 层 传动链映射
- 状态： [x]
- 优先级：P0
- 依赖：T2.1
- 产出：
  - 齿轮箱与侧别映射模块
- 验收标准：
  - 显式实现映射（`tau_j <-> tau_m`）。
  - 实现反射惯量：`J_ref = J_motor * gear_ratio^2`。
  - 第 1 层矩阵中不出现隐式齿轮比注入。

### T2.3 第 3 层 摩擦模型（核心）
- 状态： [x]
- 优先级：P0
- 依赖：T2.2
- 产出：
  - 可配置的库仑 + 粘性摩擦模块
- 验收标准：
  - 支持按关节配置参数。
  - 诊断输出可分离摩擦扭矩分量。
  - 预留 Stribeck 接口（1.0 可关闭）。

### T2.4 第 4 层 载荷注入
- 状态： [x]
- 优先级：P0
- 依赖：T2.1
- 产出：
  - 运行时载荷模型（`mass`, `CoM`, `inertia`）
- 验收标准：
  - 载荷与基座/连杆名义惯量严格分离。
  - 支持空载/带载运行时切换。
  - 逆动力学输出能体现载荷变化。

### T2.5 液压平衡器（J2）
- 状态： [x]
- 优先级：P1
- 依赖：T2.1
- 产出：
  - 仅作用于关节 2 的 HWC 模块
- 验收标准：
  - HWC 扭矩可作为独立分量输出。
  - 提供启用/禁用开关用于消融。

## 里程碑 M3：辨识与控制核心

### T3.1 逆动力学聚合器
- 状态： [x]
- 优先级：P0
- 依赖：T2.1, T2.2, T2.3, T2.4
- 产出：
  - 统一逆动力学 API
- 验收标准：
  - 返回总扭矩与分层扭矩分解。
  - 明确返回量侧别（`joint-side` 或 `motor-side`）。
  - 支持轨迹批输入。

### T3.2 最小参数辨识流水线
- 状态： [x]
- 优先级：P0
- 依赖：T3.1, T1.3
- 产出：
  - 参数配置 + 拟合脚本 + 参数快照
- 验收标准：
  - 支持参数 mask/freeze。
  - 支持分阶段拟合（先重力/摩擦，再传动）。
  - 同配置同随机种子可复现参数文件。

### T3.3 串级 PD/PID 核心回放
- 状态： [x]
- 优先级：P1
- 依赖：T1.3
- 产出：
  - 控制器回放/评估模块
- 验收标准：
  - 至少复现论文的 PD 路径。
  - 使用 `tau_fb_meas` 作为反馈辨识主信号，并对 `tau_meas - tau_ff` 做一致性校验（不要求严格恒等）。
  - 输出测试轨迹每轴误差统计。

## 里程碑 M4：验证与交付

### T4.1 验证测试套件
- 状态： [x]
- 优先级：P0
- 依赖：T3.1
- 产出：
  - 自动化验证脚本/测试
- 验收标准：
  - 包含：逆扭矩验证、零速度重力测试、能量一致性、`M(q)` 对称性。
  - 适用处默认容差包含 `1e-6` 检查。
  - 同时输出机器可读和人工可读报告。

### T4.2 基准指标报告
- 状态： [x]
- 优先级：P0
- 依赖：T4.1, T3.2
- 产出：
  - `reports/engineering_1_0_metrics.md`
- 验收标准：
  - 报告每轴与全轴平均 `NRMSE`、`R^2`。
  - 明确说明模式（`prediction` 或 `simulation`）。
  - 明确说明是否使用了 raw-only 字段。

### T4.3 CLI 入口
- 状态： [x]
- 优先级：P1
- 依赖：T3.2, T4.1
- 产出：
  - 命令入口：
    - `run_id`
    - `fit_params`
    - `eval_model`
- 验收标准：
  - 拟合与评估支持单命令执行。
  - 退出码与日志行为稳定并有文档说明。

### T4.4 1.0 冻结包
- 状态： [x]
- 优先级：P0
- 依赖：以上全部
- 产出：
  - 冻结参数集
  - 发布说明（`docs/release_engineering_1_0.md`）
- 验收标准：
  - 同输入复跑，指标在容差内可复现。
  - 核心测试全部通过。
  - 建模假设完整列出。

## 完成定义（Engineering 1.0 DoD）
- [x] 四层模型已实现且可独立开关。
- [x] 在 benchmark 测试切分上可运行逆动力学扭矩预测。
- [x] 验证套件通过并产出报告。
- [x] 参数快照与 CLI 工作流可复现。

## 里程碑 M5：总扭矩逆动力学修复（1.0+）

### T5.1 分段辨识目标（静态/动态分治）
- 状态： [x]
- 优先级：P0
- 依赖：T3.2
- 产出：
  - `configs/fit_params_t3_2.json`（`target_weighting`）
  - `kr300_param_fit.py`（分段加权目标）
- 验收标准：
  - 对近静态、动态、过渡段支持不同权重。
  - 参数快照记录分段阈值与样本数。

### T5.2 观测层移除（纯物理主线）
- 状态： [x]
- 优先级：P0
- 依赖：T5.1
- 产出：
  - `kr300_inverse_dynamics.py`（移除 observation layer 逻辑）
  - `kr300_param_fit.py`（移除 observation layer 拟合）
  - `configs/fit_params_*_noobs.json`（无观测层主线配置）
  - `params/identified_params_*_noobs.json`（无观测层主线快照）
- 验收标准：
  - `batch_compute` 接口不再接受 `apply_observation_layer`。
  - 新主线快照不含 `observation_layer` 字段。
  - 评测与绘图仅输出纯物理结果，不再区分 with/without obs。

### T5.3 `tau_ref_ff` 约束惯性辨识（mass/CoM/principal inertia）
- 状态： [x]
- 优先级：P0
- 依赖：T5.1
- 产出：
  - `kr300_inertial_identification.py`
  - `configs/fit_inertial_tau_ff.json`
  - `params/identified_inertial_tau_ff.json`
  - `reports/inertial_identification_tau_ff_report.md`
- 验收标准：
  - 目标信号使用 `tau_ref_ff`（motor-side）并显式映射到 joint-side。
  - 质量参数满足 `mass>0`。
  - 主惯量参数满足可实现物理约束（正值 + 三角不等式）。

### T5.4 HWC（J2）等效参数辨识（含量级约束）
- 状态： [x]
- 优先级：P0
- 依赖：T5.3
- 产出：
  - `kr300_hwc_identification.py`
  - `configs/fit_hwc_tau_ff.json`
  - `params/identified_hwc_tau_ff.json`
  - `reports/hwc_identification_tau_ff_report.md`
- 验收标准：
  - 基于 `tau_ref_ff`（motor-side）映射 joint-side 后辨识 J2 HWC 等效项。
  - 含 HWC/重力同量级约束（`|tau_hwc|/|g_j2|`）。
  - 报告输出辨识前后 RMSE 与量级比统计。

## 里程碑 M6：noobs 持续提升路线图（清洗 + 分段）

### T6.1 统一清洗流水线（共享配置）
- 状态： [x]
- 优先级：P0
- 依赖：T5.2
- 产出：
  - `kr300_preprocess.py`
  - `configs/preprocess_noobs.json`
- 验收标准：
  - `fit/eval/plot` 统一读取同一预处理配置。
  - 支持零相位低通、异常点处理、由平滑 `qdot` 重建 `qddot`。
  - 预处理摘要写入参数快照（含 `preprocess.version`）。

### T6.2 清洗质量门禁报告
- 状态： [x]
- 优先级：P0
- 依赖：T6.1
- 产出：
  - `scripts/build_preprocess_quality_noobs.py`
  - `reports/preprocess_quality_noobs.md`
  - `reports/preprocess_quality_noobs.json`
- 验收标准：
  - 报告包含每轴滤波前后 RMS、主峰频率变化。
  - 报告包含异常样本占比。
  - 报告包含 `qddot` 噪声放大监控统计。

### T6.3 分段辨识重构（静态 -> 低速 -> 动态）
- 状态： [x]
- 优先级：P0
- 依赖：T6.1
- 产出：
  - `kr300_param_fit.py`（分段顺序与分段指标）
  - `params/stage_fit_static.json`
  - `params/stage_fit_low_speed.json`
  - `params/stage_fit_dynamic.json`
- 验收标准：
  - 静态段优先拟合库仑/静摩擦主项。
  - 低速段独立拟合 Stribeck 静摩擦项。
  - 动态段拟合粘性摩擦与反射惯量。
  - 输出 `segment_metrics`、`joint_metrics` 与复现签名。

### T6.4 noobs 评测与发布模板统一
- 状态： [x]
- 优先级：P0
- 依赖：T6.2, T6.3
- 产出：
  - `scripts/eval_identified_xml_vs_real.py`（每轴分段指标 + 失败段排名）
  - `t4_2_build_metrics_report.py`（分段 NRMSE + 复现签名）
  - `scripts/plot_real_vs_model_curves.py`（共享清洗配置）
  - `reports/xml_vs_real_inverse_dynamics_noobs.*`
  - `reports/engineering_1_0_metrics_noobs.*`
- 验收标准：
  - 报告包含 static/low_speed/dynamic/transition 分段结果。
  - 报告包含配置哈希、参数哈希、数据切分签名。
  - 所有 noobs 主线命令在 `conda nerd_py310` 下可直接复跑。

## 里程碑 M7：物理主干 + Transformer 残差（Raw优先）

### T7.1 残差训练与推理模块
- 状态： [x]
- 优先级：P0
- 产出：
  - `kr300_residual_model.py`
  - `kr300_residual_dataset.py`
  - `kr300_residual_train.py`
  - `kr300_residual_infer.py`
  - `configs/residual_noobs_transformer.json`
- 验收标准：
  - 支持从 raw 数据构建窗口样本并训练残差模型。
  - 支持绝对 Nm 限幅推理与模型缺失回退。

### T7.2 逆动力学聚合器接入残差
- 状态： [x]
- 优先级：P0
- 产出：
  - `kr300_inverse_dynamics.py`
- 验收标准：
  - 新增 `tau_residual_motor` 输出字段。
  - `tau_total_output` 支持 `physics + residual`。
  - 兼容纯物理回退。

### T7.3 评测与CLI接入残差
- 状态： [x]
- 优先级：P0
- 产出：
  - `scripts/eval_identified_xml_vs_real.py`
  - `t4_2_build_metrics_report.py`
  - `scripts/plot_real_vs_model_curves.py`
  - `kr300_cli.py`（`train_residual` / `eval_residual`）
- 验收标准：
  - 报告同时给出 pure physics 与 physics+residual 对比。
  - 曲线图支持 real / physics_only / physics+residual。
