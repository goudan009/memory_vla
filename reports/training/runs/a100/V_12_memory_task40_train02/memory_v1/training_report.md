# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | V_12_memory_task40_train02 |
| device | a100 |
| arm | memory_v1 |
| status | cancelled |
| step | 0 |
| 目标步数 | 2 |
| 归档事件 | a7d28794c4bcead47bae-ce90b1c1d6c8 |
| 归档时间 | 2026-11-30T04:56:22.047815+00:00 |
| 训练备注 | Agent Experiment 12 \| real forward/backward and checkpoint reload preflight \| Output/test_01/experiment_12 |
| 源码摘要 | dd002d8f96e4cf2cffb7fb4e96895d730a7db4268886aedaefc24b793b76379d |
| 初始权重/续训 | {"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_12_memory_task40_train02/config/web_launch.json"} |

## 2. 实际训练配置

配置来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_12_memory_task40_train02/config/web_launch.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k |
| checkpoint_interval | 2000 |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_task40_v1_200 |
| disable_early_stopping | False |
| fine_tuning_mode | full |
| freeze_action_dit | False |
| freeze_action_projector | False |
| freeze_action_vlln | False |
| freeze_llm | False |
| freeze_memory | False |
| freeze_vision | False |
| freeze_vision_projector | False |
| frozen_eagle | False |
| global_decisions_max | 128 |
| global_windows_per_step | 8 |
| gpus | 0,1,2,3 |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| image_augmentation | True |
| learning_rate | 2e-05 |
| llm_last_n_layers | 0 |
| lora_alpha | 32 |
| lora_dropout | 0 |
| lora_rank | 16 |
| lora_targets | llm,action_dit |
| max_grad_norm | 1 |
| memory_cognitive_qk_norm | none |
| memory_cognitive_residual_projection | False |
| memory_cognitive_residual_scope | eos |
| memory_conditioning | openvla |
| memory_length | 16 |
| memory_residual_readout | delta |
| microbatch | 4 |
| optimizer_eps | 1e-08 |
| original_steps | 2 |
| scheduler | constant |
| seed | 42 |
| sharding | FULL_SHARD |
| steps | 2 |
| stop_after_step | 未记录 |
| tasks | [40] |
| train_episodes | 200 |
| training_protocol | memoryvla_openvla_b1k_v1 |
| validation_enabled | False |
| validation_episodes | 0 |
| validation_gpu | 未记录 |
| validation_interval | 1000 |
| warmup_steps | 0 |
| weight_decay | 0 |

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
| records | 0 |
| first_step | 未记录 |
| last_step | 未记录 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 0 |
| loss_first100 | 未记录 |
| loss_last100 | 未记录 |
| loss_min | 未记录 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）

尚未归档匹配的终态评估。训练结束不等于评估完成。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_12_memory_task40_train02/memory_v1/events/a7d28794c4bcead47bae-ce90b1c1d6c8/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_12_memory_task40_train02/memory_v1/events/a7d28794c4bcead47bae-ce90b1c1d6c8/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/controller.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_12_memory_task40_train02/memory_v1/events/a7d28794c4bcead47bae-ce90b1c1d6c8/recorded/logs/controller.log)
