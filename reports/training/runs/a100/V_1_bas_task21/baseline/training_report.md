# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | V_1_bas_task21 |
| device | a100 |
| arm | baseline |
| status | completed |
| step | 10000 |
| 目标步数 | 10000 |
| 归档事件 | beb92da0fd21450178ec-d3a5b048e156 |
| 归档时间 | 2026-11-30T04:56:17.610105+00:00 |
| 训练备注 |  |
| 源码摘要 | 未记录 |
| 初始权重/续训 | {"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "resume", "optimizer_restored": true, "resume_checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/checkpoints/step-001000", "resume_record": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/config/resume-step-001000.json", "resume_step": 1000, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/config/ddp.json"} |

## 2. 实际训练配置

配置来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/config/ddp.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k |
| checkpoint_interval | 1000 |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_task21_v1_200 |
| frozen_eagle | True |
| global_decisions_max | 64 |
| global_windows_per_step | 2 |
| gpus | 0,1 |
| learning_rate | 1e-05 |
| microbatch | 4 |
| original_steps | 10000 |
| seed | 42 |
| steps | 10000 |
| stop_after_step | 10000 |
| tasks | [21] |
| train_episodes | 180 |
| validation_enabled | 未记录 |
| validation_episodes | 20 |
| validation_gpu | 1 |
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
| records | 10000 |
| first_step | 1 |
| last_step | 10000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 10000 |
| loss_first100 | 0.0028270321 |
| loss_last100 | 0.0027013656 |
| loss_min | 0.00013547612 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.0032939719 | 未记录 | 未记录 | 0.11431342 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 1001–2000 | 1000 | 0.0030896605 | 未记录 | 未记录 | 0.07533169 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 2001–3000 | 1000 | 0.0029918983 | 未记录 | 未记录 | 0.084478451 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 3001–4000 | 1000 | 0.0028325683 | 未记录 | 未记录 | 0.089389496 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 4001–5000 | 1000 | 0.0028489404 | 未记录 | 未记录 | 0.081840056 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 5001–6000 | 1000 | 0.0027364035 | 未记录 | 未记录 | 0.071568929 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 6001–7000 | 1000 | 0.002665956 | 未记录 | 未记录 | 0.091168941 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 7001–8000 | 1000 | 0.0033077695 | 未记录 | 未记录 | 0.10001468 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 8001–9000 | 1000 | 0.0029907997 | 未记录 | 未记录 | 0.071621338 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 9001–10000 | 1000 | 0.0028314885 | 未记录 | 未记录 | 0.086791783 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| 0 | 6630 | 0.0029344111 |
| 1 | 3370 | 0.0030072139 |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 1000 | 0.0027900063 | 未记录 |
| 2000 | 0.0027613138 | 未记录 |
| 3000 | 0.0027747865 | 未记录 |
| 4000 | 0.0028024276 | 未记录 |
| 5000 | 0.0027830626 | 未记录 |
| 6000 | 0.0028169129 | 未记录 |
| 7000 | 0.0028317652 | 未记录 |
| 8000 | 0.0028034932 | 未记录 |
| 9000 | 0.0028395627 | 未记录 |
| 10000 | 0.0027946007 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| decisions_per_second_end_to_end | 10000 | 0 | 21.791341 | 10.579424 | 31.186905 |
| gradient_norm | 10000 | 0 | 0.086651879 | 0.015815213 | 13.375723 |
| loss | 10000 | 0 | 0.0029589457 | 0.00013547612 | 0.033106395 |
| peak_allocated_gib | 10000 | 0 | 33.109565 | 25.875687 | 33.110905 |
| seconds | 10000 | 0 | 2.9704611 | 2.0521433 | 3.829083 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 10000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/checkpoints/step-010000 |
| 2000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/checkpoints/step-002000 |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）

尚未归档匹配的终态评估。训练结束不等于评估完成。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task21/baseline/events/beb92da0fd21450178ec-d3a5b048e156/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task21/baseline/events/beb92da0fd21450178ec-d3a5b048e156/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/baseline_torchrun.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task21/baseline/events/beb92da0fd21450178ec-d3a5b048e156/recorded/logs/baseline_torchrun.log)
- [recorded/logs/baseline_validation.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task21/baseline/events/beb92da0fd21450178ec-d3a5b048e156/recorded/logs/baseline_validation.log)
- [recorded/logs/controller_2plus2.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task21/baseline/events/beb92da0fd21450178ec-d3a5b048e156/recorded/logs/controller_2plus2.log)
- [recorded/logs/memory_v1_torchrun.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task21/baseline/events/beb92da0fd21450178ec-d3a5b048e156/recorded/logs/memory_v1_torchrun.log)
- [recorded/logs/memory_v1_validation.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task21/baseline/events/beb92da0fd21450178ec-d3a5b048e156/recorded/logs/memory_v1_validation.log)
- [recorded/logs/policy_baseline.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task21/baseline/events/beb92da0fd21450178ec-d3a5b048e156/recorded/logs/policy_baseline.log)
- [recorded/logs/policy_memory_v1_step-003000_port5561.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task21/baseline/events/beb92da0fd21450178ec-d3a5b048e156/recorded/logs/policy_memory_v1_step-003000_port5561.log)
