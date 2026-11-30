# 运行进度

> 当前动作：功能实现与CPU/浏览器验收完成，按用户最新要求暂停，等待新的训练授权。
> 完成量：Train005正式0/6000步；GPU工程预检0步；Train001追加0步；无新训练或排队作业。
> 下一步：用户授权后才进行两卡性能预检和真实严格恢复验收，再选择硬件配置及启动Train005。
> Agent Session：Codex /root，2026-11-30。
> 机器：4090工作台8765；候选A100 GPU2/3（0/1为其他项目活动进程）。
> 代码版本：main；授权计划658a40b；上游ace36d935b376fbf25cd56371e23877b95407c40。
> 配置：task.md、../workflow/plan-v036.json、../workflow/train005-prepared-recipe.json。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 代码与身份核对 | 已完成 | 工作台next identity=train005；Train001/002/004完成6000，Train003保留2000；GPU2/3空闲。 |
| Observation Stride框架 | 已完成 | stride1/2/4/8、phase0；原生随机分片及连续16帧动作保留；stride1与原生逐项一致。 |
| 追加训练框架 | CPU验收完成；GPU待验收 | strict与additional分离，独立记录/谱系；Train001预留6000+9000→15000，LR/scheduler未定，不启动。 |
| 工作台适配与回归 | 已上线并验收 | 105项定向Python、26项Node、隔离Firefox与线上只读验收通过。额外旧清理测试3失败在原代码同样复现，见framework-acceptance.md。 |
| CPU采样覆盖审计 | 已完成 | stride1=580495/567shards；stride8=72645/71shards；首轮覆盖100%，同轮多卡重复0，6000步5.285980等效Epoch；阶段标签缺失。 |
| 两A100吞吐预检 | 暂停；未执行 | 候选8×4、16×2、32×1均Batch64；本次无显存/吞吐实测，未选最终方案。 |
| 严格恢复验收 | 暂停；未执行 | CPU游标/优化器/调度器回归通过；真实GR00T DDP暂停恢复待授权。 |
| Train005正式启动 | 暂停；未执行 | 无job ID、无排队、无checkpoint；不自动提交。 |
| 日志验证与自动归档 | 框架完成；训练结果未产生 | 新统计与续训谱系接入原归档；固定验证协议保留；尚无Train005验证/闭环结果。 |

证据：cpu-sampling-audit.json、framework-acceptance.md、../workflow/train001-continuation-reservation.json。最新用户要求覆盖v035中的“预检后直接启动”。
