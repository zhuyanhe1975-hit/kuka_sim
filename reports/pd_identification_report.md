# PD 参数辨识报告

- 配置：`/home/yhzhu/Industrial Robot/kuka/configs/pd_identification.json`
- 模型：`PD`
- dt：0.004000 s
- 训练文件数：9
- 测试文件数：3

## 总体指标（按关节平均）
- Train R2: 0.638896
- Train NRMSE: 0.493891
- Test R2: 0.607729
- Test NRMSE: 0.519047

## 每轴结果
- J1: lag=1, train(R2=0.4141,NRMSE=0.7655), test(R2=0.3904,NRMSE=0.7808)
- J2: lag=0, train(R2=0.9878,NRMSE=0.1105), test(R2=0.9834,NRMSE=0.1289)
- J3: lag=3, train(R2=0.9473,NRMSE=0.2295), test(R2=0.9265,NRMSE=0.2711)
- J4: lag=3, train(R2=0.1242,NRMSE=0.9358), test(R2=0.1056,NRMSE=0.9457)
- J5: lag=3, train(R2=0.3777,NRMSE=0.7888), test(R2=0.2562,NRMSE=0.8624)
- J6: lag=3, train(R2=0.9823,NRMSE=0.1332), test(R2=0.9843,NRMSE=0.1253)
