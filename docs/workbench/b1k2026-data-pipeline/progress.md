# 数据流水线优化进度

当前：CPU与独立80步GPU验收完成，正式训练仍暂停。Agent Session Codex /root，控制4090，执行A100。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 真实流水线分项计时 | 完成初次定位 | 两片1012/1022样本：准备62.01/60.74秒，其中视频39.28/37.10秒、样本处理21.20/22.73秒、parquet1.26/0.71秒、序列化1.32/1.62秒。初次探针只覆盖部分processor overrides，分项用于定位；最终对照已补齐固定上游setup全部overrides。A100可用CPU内存405GiB，GPU0/1/3其他进程保留。 |
| 最小瓶颈改造 | 完成 | 可配spawn准备进程、有界Shard预取及torchcodec线程；按位置消费而非完成顺序。默认1/1/auto兼容。未修改上游或科学配置。工作台recipe及源码摘要包含参数。 |
| 一致性与吞吐验收 | 完成 | 90项回归通过；真实CPU三组各6Shard/6115样本：1/1/auto=379.42秒、2/2/auto=207.67秒、2/2/1线程=113.08秒（54.08 decisions/s，3.35倍供给）。三组摘要/游标/RNG相同；两个并发配置各跨片恢复32样本精确一致。独立GPU作业b1k2026__v0__v00__train006__preflight001，A100 GPU2 UUID996ed9bb，Micro64/acc1/Batch64，已step50严格恢复至80、5120样本，完整checkpoint与进程退出已核对。step3–34跨片1.7203秒/步、37.20 decisions/s，相对历史同硬件2.035倍；显存分配峰值42.766GiB。全部loss/grad有限、抽样模块更新非零。源码ebd0cde0a4affb7afd49395d1c7ae40baba0e01520c67f689d038be7c78651ee，recipe92f87bccbac137ead3eaabf15337726b611d4efe84ffac96690b0ed91f43289f。初次源码变化拒绝后核对无作业、同步预检，同身份只成功提交一次。 |
| 参数与性能证据交付 | 报告与归档完成 | report.md、reusable-settings.json及workflow CPU/GPU证据已保存；现有归档器用显式refresh-run导出工程记录，44个归档payload SHA256校验通过。双卡新流水线、长程及闭环未验收；Train005正式与Train001续训仍暂停。专属工程权重按工作台预览/确认清理，结果见cleanup-receipt.json。 |
