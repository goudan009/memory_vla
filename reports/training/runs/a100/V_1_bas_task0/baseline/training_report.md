# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | V_1_bas_task0 |
| device | a100 |
| arm | baseline |
| status | completed |
| step | 3000 |
| 目标步数 | 3000 |
| 归档事件 | 5dfa2912b231e46c7447-73370ce0d028 |
| 归档时间 | 2026-11-30T04:56:20.355382+00:00 |
| 训练备注 |  |
| 源码摘要 | 未记录 |
| 初始权重/续训 | {"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "resume", "optimizer_restored": true, "resume_checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/baseline/checkpoints/step-001000", "resume_record": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/baseline/config/resume-step-001000.json", "resume_step": 1000, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/baseline/config/ddp.json"} |

## 2. 实际训练配置

配置来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/baseline/config/ddp.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k |
| checkpoint_interval | 1000 |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_task0_v1_200 |
| frozen_eagle | True |
| global_decisions_max | 96 |
| global_windows_per_step | 3 |
| gpus | 1,2,3 |
| learning_rate | 1e-05 |
| microbatch | 4 |
| original_steps | 1000 |
| seed | 42 |
| steps | 1000 |
| stop_after_step | 3000 |
| tasks | [0] |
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
| records | 3000 |
| first_step | 1 |
| last_step | 3000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 3000 |
| loss_first100 | 0.0025681113 |
| loss_last100 | 0.0021974344 |
| loss_min | 0.00026945632 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.0033459747 | 未记录 | 未记录 | 0.049056583 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 1001–2000 | 1000 | 0.0029497749 | 未记录 | 未记录 | 0.044353192 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 2001–3000 | 1000 | 0.0027988473 | 未记录 | 未记录 | 0.041572385 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| 0 | 469 | 0.0035333206 |
| 1 | 469 | 0.0032818867 |
| 2 | 469 | 0.0030592027 |
| 3 | 469 | 0.0029766949 |
| 4 | 469 | 0.0028822914 |
| 5 | 469 | 0.0028170332 |
| 6 | 186 | 0.0021206743 |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 0 | 0.0042052847 | 未记录 |
| 1000 | 0.0034143548 | 未记录 |
| 2000 | 0.0034924422 | 未记录 |
| 3000 | 0.0034659203 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| decisions_per_second_end_to_end | 3000 | 0 | 31.857747 | 14.883831 | 40.317756 |
| gradient_norm | 3000 | 0 | 0.044994053 | 0.010754118 | 1.2700242 |
| loss | 3000 | 0 | 0.0030315323 | 0.00026945632 | 0.016092368 |
| peak_allocated_gib | 3000 | 0 | 33.131573 | 25.900743 | 33.135677 |
| seconds | 3000 | 0 | 3.1822618 | 2.3810849 | 6.1027298 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 3000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/baseline/checkpoints/step-003000 |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）

尚未归档匹配的终态评估。训练结束不等于评估完成。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task0/baseline/events/5dfa2912b231e46c7447-73370ce0d028/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task0/baseline/events/5dfa2912b231e46c7447-73370ce0d028/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/baseline_torchrun.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task0/baseline/events/5dfa2912b231e46c7447-73370ce0d028/recorded/logs/baseline_torchrun.log)
- [recorded/logs/baseline_validation.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task0/baseline/events/5dfa2912b231e46c7447-73370ce0d028/recorded/logs/baseline_validation.log)
- [recorded/logs/controller.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task0/baseline/events/5dfa2912b231e46c7447-73370ce0d028/recorded/logs/controller.log)
- [recorded/logs/controller_extend_5000.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_bas_task0/baseline/events/5dfa2912b231e46c7447-73370ce0d028/recorded/logs/controller_extend_5000.log)
