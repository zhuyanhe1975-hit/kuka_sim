# KR300 数据契约（T1.2）

本文档定义 KR300 工程 1.0 的统一数据接口与字段语义。  
目标：让后续动力学、控制、辨识模块都基于同一份标准输入输出。

## 1. 统一数据对象
标准对象：`CanonicalData`（见 `kr300_data_loader.py`）。

字段与形状：
- `q: (6, T)` 关节位置（joint-side）
- `qdot: (6, T)` 关节速度（joint-side）
- `qddot: (6, T)` 关节加速度（joint-side）
- `tau: (6, T)` 电机总扭矩（motor-side，`tau = tau_ff + tau_fb`）
- `tau_ff: (6, T)` 前馈扭矩（motor-side）
- `tau_fb: (6, T)` 反馈扭矩（motor-side）
- `time: (T,)` 时间戳（秒）
- `meta: dict` 元信息（数据源、单位模式、采样间隔、传感器约定等）

## 2. 原始字段到标准字段映射
原始 `.mat` 字段（论文 raw data）：
- `q_se_meas`, `q_mot_meas`
- `qd_se_meas`, `qd_mot_meas`
- `tau_meas`, `tau_fb_meas`, `tau_ref_ff`
- `time`

映射规则：
- 主轴 J1-J3：优先使用副编码器（SE）。
- 腕轴 J4-J6：使用电机侧测量。
- 因此：
  - `q = [q_se_meas[0:3]; q_mot_meas[3:6]]`
  - `qdot = [qd_se_meas[0:3]; qd_mot_meas[3:6]]`
- `qddot` 由 `qdot` 对时间数值求导得到。
- `tau = tau_meas`
- `tau_fb = tau_fb_meas`
- `tau_ff = tau_ref_ff`

## 3. 单位规范
加载器支持两种单位模式（`unit_mode`）：
- `deg`：保留原始角度体系（deg/deg/s/deg/s^2）
- `rad`：转换到弧度体系（rad/rad/s/rad/s^2）

工程默认：
- 推荐 `unit_mode=\"rad\"`，用于所有物理计算。
- 扭矩始终为 `Nm`，不做单位转换。

## 4. 侧别与参考系约定
- `q, qdot, qddot`：关节侧（joint-side）广义坐标量。
- `tau, tau_ff, tau_fb`：电机侧（motor-side）扭矩量（来自实测/控制器输出）。
- 若后续模块需要关节侧扭矩，必须显式通过传动映射转换，不得隐式混用。

## 5. 目录级加载行为
`load_raw_directory(raw_dir)` 会读取并按文件名排序拼接所有 `recording_*.mat`：
- 所有 `(6, T)` 字段按时间维 `hstack` 拼接。
- `time` 会做分段平移，保证合并后时间单调递增。
- `meta` 记录文件列表、数量、单位模式与约定说明。

## 6. 错误处理约定
- 若缺失必需字段，抛出 `KeyError` 并给出缺失键名。
- 若目录下无 `recording_*.mat`，抛出 `FileNotFoundError`。
- 若 `unit_mode` 非 `deg/rad`，抛出 `ValueError`。

## 7. 代码入口
- 单文件加载：`load_raw_recording(path, unit_mode=\"rad\")`
- 目录加载：`load_raw_directory(raw_dir, unit_mode=\"rad\")`

## 8. 验收对应（T1.2）
- [x] 原始字段映射到统一命名。
- [x] 标准输出包含：`q, qdot, qddot, tau, tau_ff, tau_fb, time`。
- [x] `deg->rad` 转换路径已文档化并在测试中验证。
