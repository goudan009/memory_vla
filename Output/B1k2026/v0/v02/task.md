# V0.2 全身 FK Loss：Train009-20k 权重初始化

> 摘要：在原生 GR00T N1.7 流匹配损失上加入双臂全身 FK 末端位置监督，探索有限数据下的首次操作精度。只训练改动组，不启动无改动续训对照。

## 锁定配置

- 父权重：B1K2026 / V0.0 Train009 原始 step020000，SHA256 2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8。独立 V0.2 训练身份；fresh optimizer/scheduler，不继承父游标或优化器状态。
- Task40 原180/20 split，global_random、stride1、seed42、有效batch64；冻结范围不变。A100 GPU2/3 空闲时使用，优先GPU3。恒定LR1e-5，额外2000步，保存500/1000/2000。
- FK：原生相对动作解码、底盘物理速度按30Hz积分、躯干双臂、USD EEF helper offset，前8步位置MSE，原生有效掩码及真实episode边界；FP32。噪声数据比例平方加权。第一真实微批次各rank合并的输出梯度范数校准至7.5%，固定lambda。保留FM及推理网络，不增加参数。

## 验收

1. CPU回归、真实数据decoder/FK一致性、梯度和原生overlay数据接线正确。
2. 工作台正式preview/start，实际宿主训练PID、GPU占用、首步和连续步数、实际LR、FK权重及非零参数更新。
3. 2000步按预算完成且独立权重有效；闭环评估另行安排，以现有Train009-20k为探索性基线。不得新增无改动续训对照。
