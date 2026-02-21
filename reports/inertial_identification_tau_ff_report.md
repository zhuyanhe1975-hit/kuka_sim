# tau_ref_ff 约束惯性参数辨识报告

- 运行环境：conda `nerd_py310`
- 配置：`/home/yhzhu/Industrial Robot/kuka/configs/fit_inertial_tau_ff.json`
- MJCF：`/home/yhzhu/Industrial Robot/kuka/kr300_r2500_ultra_identified.xml`
- 拟合体：['link1', 'link2', 'link3', 'link4', 'link5', 'link6']
- 目标：`tau_ref_ff`（motor-side）映射到 joint-side 后拟合 Layer1 逆动力学

## 约束
- 质量：`mass > 0`（log 参数化）
- 主惯量：通过 `abc -> (Ixx,Iyy,Izz)` 参数化确保正值与三角不等式可实现
- 边界：{'mass_ratio_min': 0.35, 'mass_ratio_max': 2.5, 'com_delta_max': 0.08, 'inertia_ratio_min': 0.3, 'inertia_ratio_max': 3.0}

## 指标（joint-side）
- RMSE 拟合前：196.718760
- RMSE 拟合后：186.332516
- 加权RMSE 拟合前：187.199638
- 加权RMSE 拟合后：178.287468

## 优化器
- success: True
- status: 2
- message: `ftol` termination condition is satisfied.
- nfev: 10

- 参数输出：`params/identified_inertial_tau_ff.json`
