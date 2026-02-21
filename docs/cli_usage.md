# KR300 CLI 使用说明（Engineering 1.0）

统一入口脚本：`kr300_cli.py`

## 环境
- 默认使用：conda `nerd_py310`

## 命令

### 1) 参数拟合
```bash
conda run -n nerd_py310 python kr300_cli.py fit_params
```

可选参数：
- `--dyn-config`（默认 `configs/fit_params_t3_2.json`）
- `--pd-config`（默认 `configs/pd_identification.json`）

说明：
- 会执行动力学参数拟合（T3.2）和 PD 参数辨识主线。

### 2) 逆动力学验证
```bash
conda run -n nerd_py310 python kr300_cli.py run_id
```

可选参数：
- `--raw-dir`（raw 数据目录）
- `--out-json`（默认 `reports/t4_1_validation_report.json`）
- `--out-md`（默认 `reports/t4_1_validation_report.md`）

### 3) 指标报告
```bash
conda run -n nerd_py310 python kr300_cli.py eval_model
```

说明：
- 生成 `reports/engineering_1_0_metrics.md` 与 `reports/engineering_1_0_metrics.json`。

## 退出码
- `0`：命令成功
- 非 `0`：命令失败（参数错误或运行异常）

