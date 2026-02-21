# 机器人辨识基准关键信息

来源 PDF：`/home/yhzhu/Industrial Robot/kuka/Robot_Identification_Benchmark_Description.pdf`  
论文：**Dataset and Baseline for an Industrial Robot Identification Benchmark**  
版本：**2.0**（2023-04-09）

## 1. 基准范围与机器人
- 机器人：**KUKA KR300 R2500 ultra SE**。
- 6 自由度，12 个状态（每个关节的 `q` 与 `qdot`）。
- 额定负载：**300 kg**；机器人质量：**1120 kg**；工作半径：**2500 mm**。
- 论文明确强调的非线性效应：
  - 全关节齿隙（backlash），
  - 位姿相关惯量与重力，
  - 科里奥利/离心效应，
  - 液压平衡器效应，
  - 非线性摩擦（受温度影响，可能随时间变化）。
- 机械本体未改动；控制器为基于 B&R 的自研控制系统。

## 2. 数据集压缩包（表 1）
- `Robot_Identification_Benchmark_Description.pdf`：说明文档。
- `Robot_Identification_Benchmark_Without_Raw_Data.rar`：用于 forward/inverse 黑箱辨识的基准 train/test `.mat` 文件。
- `Robot_Identification_Benchmark_With_Raw_Data.rar`：高频原始实验数据 + MATLAB 后处理/基线脚本。
- `Robot_Identification_Benchmark_Videos.rar`：每个实验的视频，时间戳与 raw 数据对齐。

## 3. 实验设计（2.1 节）
- 总轨迹数：**36**。
- 每条轨迹时长：**60.6 s**。
- 每条轨迹重复执行 **2 次**。
- 总测量时长：约 **73 min**（`2 * 36 * 60.6 s`）。
- 基准划分：
  - 训练：**33 条轨迹 x 2**，约 **67 min**。
  - 测试：**3 条轨迹 x 2**，约 **6 min**。
- 所有轨迹都从 home 位开始并回到 home 位，便于物理可行地拼接与打乱。

### 轨迹参数化
- 每个关节轨迹由正弦/余弦和构成，系数为 `A, B`。
- 参数设置：
  - 每个频率 `V = 10` 组系数，
  - 优化时使用 `K = 60` 个粗时间点，
  - 频率网格从 `1/60 Hz`（约 0.0166 Hz）到 **1 Hz**。
- 执行/控制匹配的高频轨迹：
  - `dt = 4 ms`，60.6 s 下 `K = 15147`。
- 优化实现：
  - MATLAB + CasADi + IPOPT，
  - 目标函数 `J = 0`（可行性问题），
  - 约束确保关节位置/速度/加速度/jerk 限制，以及起止时各阶导为 0。

## 4. 到基准数据的后处理（2.2 节）
- 原始测量为高频（后处理脚本上下文中采样 4 ms）。
- 基准数据被滤波并重采样到 **100 ms（10 Hz）**。
- 列表中的滤波设置：
  - 低通 IIR，4 阶，
  - 通带频率 2 Hz，
  - 通带纹波 0.2，
  - 等效采样率 250 Hz（`dt=0.004 s`），
  - 使用 `filtfilt` 做零相位滤波。
- 降采样系数：**25**（`4 ms -> 100 ms`）。
- 基准数据规模：
  - 训练：**39988** 个时间步。
  - 测试：**3636** 个时间步。

### 扭矩测量说明
- 通过测量电机绕组电流并结合扭矩常数换算扭矩。
- 论文中的电机扭矩包含前馈与反馈两部分。

## 5. Forward 与 Inverse 任务定义（3 节）

### Forward 任务
- 输入：电机扭矩 `tau`（6 通道，Nm）。
- 输出：关节位置 `q`（6 通道，deg）。
- 推荐评估模式：**simulation mode**。
- 论文中的 forward 形式：
  - `qdd = M(q)^(-1) * (U*tau_M - C(q,qdot)qdot - g(q) - tau_F(qdot) - tau_H(q))`。

### Inverse 任务
- 输入：时间平移后的 `[q, qdot, qdd]`（18 通道；deg, deg/s, deg/s^2）。
- 输出：电机扭矩 `tau`（6 通道，Nm）。
- 推荐评估模式：**one-step prediction mode**。
- 必需时间平移：**4 ms**（补偿反馈控制计算延迟）。
- 论文中的 inverse 形式：
  - `tau_FF = U^(-1) * ( M(qR)qddR + C(qR,qdotR)qdotR + g(qR) + tau_F(qdotR) + tau_H(qR) )`。

## 6. 原始数据通道（表 3）
每个实验的 raw 文件（未滤波，250 Hz）包含：
- `qR`（参考关节位置，deg），
- `qdotR`（参考关节速度，deg/s），
- 电机 resolver 测得的关节位置，
- 副编码器测得的关节位置，
- 电机 resolver 测得的关节速度，
- 副编码器测得的关节速度，
- 绝对电机扭矩 `tau = tauFF + tauFB`（Nm），
- 模型前馈扭矩 `tauFF`（Nm），
- 反馈控制器扭矩 `tauFB`（Nm）。

## 7. 评估指标（4 节）
- 需同时报告每关节指标和全关节平均指标。
- 指标：
  - NRMSE，
  - `R^2`（采用论文中的定义形式）。
- 关节数：`N=6`。
- 指标公式用到的步数：
  - 测试 `K=3636`，训练 `K=39988`。
- 报告要求：明确写出使用 `prediction` 还是 `simulation` 模式。
- 报告单位：角度 deg，扭矩 Nm。

## 8. 基线模型与数值（5 节）

### Forward 基线
- 线性状态空间基线（MATLAB System Identification Toolbox），数据归一化。
- 使用 `n4sid`（更新版基线），状态维度固定为 12，focus 为 simulation。
- 测试集平均指标（全关节）：
  - NRMSE：**0.82517**
  - `R^2`：**31.1422%**

### Inverse 基线
- 一步线性映射 `tau = A [q; qdot; qdd]`。
- 系数通过 `fminunc` 优化。
- 测试集平均指标（全关节）：
  - NRMSE：**0.6085**
  - `R^2`：**62.0035%**

### 重要讨论点
- 停机/低速阶段对黑箱模型非常困难：相似的位置输出可能对应明显不同的扭矩需求（静摩擦影响）。
- 拼接序列中低速窗口大致出现在：
  - 0-5 s、55-65 s、115-125 s 等。

## 9. 物理/控制模型细节（附录 A）

### 完整动力学结构
- `M(q)qdd + C(q,qdot)qdot + g(q) + tau_F(qdot) + tau_H(q) = U*tau_M`。
- 包含：
  - 惯量、科里奥利/离心、重力，
  - 非线性摩擦，
  - 液压平衡器，
  - 对角齿轮传动矩阵 `U`。

### 控制器结构
- 命令电机扭矩为 PD + 前馈：
  - `tau_M = tau_FF + P(qR - q) + D(qdotR - qdot)`。
- `P` 与 `D` 是对角增益矩阵。
- 主轴（J1-J3）尽可能使用连杆侧副编码器。
- 腕轴（J4-J6）使用电机侧传感器。
- 文中简化关系：`q ≈ U*Theta`。

### 液压平衡器（HWC）
- 建模为仅作用于关节 2 的静态液压扭矩：
  - `tau_H = [0, tau_H,S, 0, 0, 0, 0]^T`。
- 来自机构几何与气体状态方程（附录公式）。

### 摩擦模型
- 非线性摩擦形式：
  - `tau_F(qdot) = fasym + fv*qdot + fc*tanh(sf*qdot) + fa*tanh(fb*qdot)`。
- 含非对称偏置、粘性项、平滑库仑项与退化饱和项。

## 10. 技术细节（附录 C）

### 实验中使用的关节限位（表 7，应用子集）
- J1：`q in [-90, 90] deg`，`|qdot| <= 63.4 deg/s`
- J2：`q in [-30, 40] deg`，`|qdot| <= 61.7 deg/s`
- J3：`q in [-110, 40] deg`，`|qdot| <= 59.5 deg/s`
- J4：`q in [-180, 180] deg`，`|qdot| <= 91.5 deg/s`
- J5：`q in [-90, 90] deg`，`|qdot| <= 84.8 deg/s`
- J6：`q in [-180, 180] deg`，`|qdot| <= 131.3 deg/s`

### 控制/软件时序（表 8）
- 状态机：确定性，**4 ms**。
- 诊断系统：确定性，**4 ms**。
- 测量处理：确定性，**4 ms**（可设为 0.8 ms）。
- 位置反馈控制：确定性，**0.8 ms**（1250 Hz）。
- 速度反馈控制：确定性，**0.2 ms**（2500 Hz）。
- 电流反馈控制：确定性，**0.05 ms**（20 kHz）。
- OPC-UA 服务：非确定性，视任务和数据量在 **4 ms 到 10 s**。

### 传感器备注（表 10 + 正文）
- 主轴可用副编码器，电机侧 resolver 也用于测量。
- 传感器信号采用 **1000 Hz** 一阶低通（副编码器与 resolver）。
- 连杆侧有效分辨率受齿轮变形/齿隙影响；实际不确定度约 **0.01 deg 到 0.05 deg**（与轨迹和载荷相关）。

## 11. 对本仓库的直接启示
- 若仅用 benchmark-ready 文件，应保持与论文基线可比（10 Hz 滤波数据）。
- 若使用 raw 250 Hz 通道，必须在报告中显式声明。
- 做 inverse 扭矩学习/控制调参时，应保留论文要求的 4 ms 时移逻辑。
- 低速阶段应作为专项挑战段处理，而非简单视为噪声。

## 12. 启动提醒
本仓库应将此文件作为基准首读材料，按需再回读 PDF：
- `ROBOT_IDENTIFICATION_BENCHMARK_KEYPOINTS.md`
