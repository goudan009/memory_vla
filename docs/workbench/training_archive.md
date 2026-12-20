# 训练自动归档

归档保留工作台运行证据，不启动、停止或修改训练与评估。GPU 作业仍由原工作台控制。

## 运行与核验

4090 上的用户定时器 `memory-vla-training-archive.timer` 每五分钟扫描。新证据写到本地 `outputs/shared/training_archive/evidence/`，扫描状态写在 `outputs/shared/training_archive/state.json`。旧单元里即使仍有 `--publish`，当前 CLI 也只做本地归档，不暂存、提交或推送 Git。已发布的 [历史索引](../../reports/training/README.md) 和归档保留，不由定时器改写。

```sh
systemctl --user status memory-vla-training-archive.timer
journalctl --user -u memory-vla-training-archive.service -n 30 --no-pager
python3 scripts/training_archive.py --verify-only
```

需要授权后手动补录时，用 `python3 scripts/training_archive.py --once --devices a100 --backfill <run>`，仍只写本地。重复扫描按实际作业和终态去重；单设备离线不会阻断另一设备，恢复连接后可补收终态。删除作业或回收输出前，先核对原始证据及归档。

## 归档哪些证据

- 运行配置、数据划分、checkpoint 元数据、恢复事件及冻结源码身份。
- 原始逐步指标 JSONL、日志尾部；完整日志保留在原设备，归档注明截取边界。
- 已完成或中断的闭环结果及实际有效回合。缺失身份或指标保留未知，不从训练 loss 推断闭环成功。
- 每次归档的 `MANIFEST.json` 记录来源、字节数和 SHA-256；原指标可按分块重组，历史源码从已有归档兼容入口校验。

## Git 提交范围

只提交审阅过的方案、终态摘要和必要最小证据，注明 job/run/checkpoint、有效分母、源码与数据身份及原始证据位置。生成日志、运行目录、源码镜像和复刻备份留在本地或实验存储，不作为源码提交；这不影响原始保存、读取和验证。

已验收的 Exp13 原始导出固定在 `Output/test_01/experiment_13/diagnostics/step016000/`，其它步数的新导出不沿用该历史 Git 例外。[旧实现与原始验收记录](https://github.com/goudan009/memory_vla/blob/a07a55756be1c71d4034b8b09d62bb8bfec635e9/docs/workbench/training_archive.md) 保留备查。边界由 [Git 跟踪回归](../../tests/test_gitignore_policy.py) 和 [本地归档回归](../../tests/test_training_archive.py) 校验。
