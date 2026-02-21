# T2.2 传动链映射检查报告

- 运行环境：conda `nerd_py310`
- 模型：`/home/yhzhu/Industrial Robot/kuka/kr300_r2500_ultra_good.xml`

## 核心映射
- 扭矩映射：`tau_j = eta * gear_ratio * tau_m`
- 反射惯量：`J_ref = J_motor * gear_ratio^2`

## 指标
- 扭矩映射往返误差（max abs）：0.000000000000e+00
- Layer-1 质量矩阵被修改误差（max abs）：0.000000000000e+00
- 反射惯量附加对角最小值：3.200000000000e+01

## 结论
- 显式扭矩映射可逆性：PASS
- 未在 Layer-1 中隐式注入传动参数：PASS
- 反射惯量显式附加：PASS
