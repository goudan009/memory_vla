# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | V_1_bas_task40 |
| device | a100 |
| arm | baseline |
| status | completed |
| step | 3000 |
| 目标步数 | 3000 |
| 归档事件 | a6058ab2ece50dab56eb-a833e59db426 |
| 归档时间 | 2026-11-30T04:56:12.765409+00:00 |
| 训练备注 |  |
| 源码摘要 | a0444a249a1061c30604df10719fc7beddf055b94b6a55b5d3962c160e5944fd |
| 初始权重/续训 | {"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task40/baseline/config/ddp.json"} |

## 2. 实际训练配置

配置来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task40/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task40/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task40/baseline/config/ddp.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k |
| checkpoint_interval | 1000 |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_task40_v1_200 |
| frozen_eagle | True |
| global_decisions_max | 128 |
| global_windows_per_step | 4 |
| gpus | 1,2 |
| learning_rate | 1e-05 |
| microbatch | 4 |
| original_steps | 3000 |
| seed | 42 |
| steps | 3000 |
| stop_after_step | 未记录 |
| tasks | [40] |
| train_episodes | 180 |
| validation_enabled | 未记录 |
| validation_episodes | 20 |
| validation_gpu | 0 |
| validation_interval | 1000 |

## 3. 实际运行与数据

| 字段 | 值 |
| --- | --- |
| prepared.mode | 未记录 |
| prepared.train_frames | 未记录 |
| prepared.val_frames | 未记录 |
| prepared.train_valid_anchors | 未记录 |
| prepared.accepted_cells | 未记录 |
| prepared.hashes | 未记录 |
| split | 未记录 |
| 初始权重分片 SHA-256 | 未记录 |
| 统计量来源 | 未记录 |

## 4. 训练指标

训练 Loss 为记录点/日志区间值；验证 Loss 单独列出。不同动作归一化、mask、噪声采样及数据划分下的 Loss 不宜直接比较。
首尾统计为最多100条日志记录；日志间隔可能大于1步，步号间隔不等于丢失训练更新。

| 字段 | 值 |
| --- | --- |
| records | 3000 |
| first_step | 1 |
| last_step | 3000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 3000 |
| loss_first100 | 0.0029462823 |
| loss_last100 | 0.0034828831 |
| loss_min | 0.0004153729 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.0036468917 | 未记录 | 未记录 | 0.049726912 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 1001–2000 | 1000 | 0.0035250655 | 未记录 | 未记录 | 0.047536391 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 2001–3000 | 1000 | 0.0033399291 | 未记录 | 未记录 | 0.047408536 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| 0 | 544 | 0.0037332175 |
| 1 | 544 | 0.0036235796 |
| 2 | 544 | 0.0035375955 |
| 3 | 544 | 0.0034859188 |
| 4 | 544 | 0.0033134623 |
| 5 | 280 | 0.0031659765 |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 0 | 0.0037181238 | 未记录 |
| 1000 | 0.0035185347 | 未记录 |
| 2000 | 0.003540935 | 未记录 |
| 3000 | 0.0036513585 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| decisions_per_second_end_to_end | 3000 | 0 | 19.525821 | 11.715487 | 29.000733 |
| gradient_norm | 3000 | 0 | 0.048223946 | 0.017373728 | 0.72106588 |
| loss | 3000 | 0 | 0.0035039621 | 0.0004153729 | 0.012891779 |
| peak_allocated_gib | 3000 | 0 | 33.128144 | 25.900713 | 33.130558 |
| seconds | 3000 | 0 | 6.5793604 | 4.045949 | 9.3466816 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 3000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task40/baseline/checkpoints/step-003000 |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）

尚未归档匹配的终态评估。训练结束不等于评估完成。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task40/baseline/events/a6058ab2ece50dab56eb-a833e59db426/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task40/baseline/events/a6058ab2ece50dab56eb-a833e59db426/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/baseline_torchrun.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task40/baseline/events/a6058ab2ece50dab56eb-a833e59db426/recorded/logs/baseline_torchrun.log)
- [recorded/logs/baseline_validation.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task40/baseline/events/a6058ab2ece50dab56eb-a833e59db426/recorded/logs/baseline_validation.log)
- [recorded/logs/controller.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task40/baseline/events/a6058ab2ece50dab56eb-a833e59db426/recorded/logs/controller.log)
- [recorded/logs/policy_V_1_bas_task40_step-003000_port5570.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task40/baseline/events/a6058ab2ece50dab56eb-a833e59db426/recorded/logs/policy_V_1_bas_task40_step-003000_port5570.log)
