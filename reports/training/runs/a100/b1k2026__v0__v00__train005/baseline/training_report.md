# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train005 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 6000 |
| 目标步数 | 6000 |
| 归档事件 | f98945b204c11b10d3e4-84c3f69fdc34 |
| 归档时间 | 2026-11-30T21:13:03.399555+00:00 |
| 训练备注 | Task40 Stride8采样覆盖对照 |
| 源码摘要 | fb8f887a26ac79ac463ea6e25f9545e45c216b99c8afd4ea0c9b04a9ed3b4b1b |
| 初始权重/续训 | {"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train005__preflight007 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| data_prefetch_shards | 2 |
| data_preparation_workers | 2 |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| depends_on | ["b1k2026__v0__v00__train004"] |
| effective_batch | 64 |
| engineering_only | False |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 64, "gradient_accumulation_steps": 1, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 5 |
| global_batch_size | 64 |
| gpus | [1] |
| gradient_accumulation_steps | 1 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 64 |
| minimum_free_mib | 70000 |
| notes | Task40 Stride8采样覆盖对照 |
| num_shards_per_epoch | 100000 |
| observation_stride | 8 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train005 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": false} |
| training.bf16 | True |
| training.eval_strategy | no |
| training.fp16 | False |
| training.logging_steps | 10 |
| training.lr_scheduler_type | cosine |
| training.max_grad_norm | 1 |
| training.optim | adamw_torch_fused |
| training.save_only_model | False |
| training.save_total_limit | 5 |
| training.tf32 | True |
| training.use_ddp | False |
| tune_diffusion_model | True |
| tune_llm | False |
| tune_projector | True |
| tune_visual | False |
| version | V_0_0 |
| video_backend | torchcodec |
| video_decode_threads | 1 |
| warmup_ratio | 0.05 |
| weight_decay | 1e-05 |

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
| records | 6000 |
| first_step | 1 |
| last_step | 6000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 6000 |
| loss_first100 | 1.0202219 |
| loss_last100 | 0.022567322 |
| loss_min | 0.013844822 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.20939117 | 0 | 9.6335067e-05 | 0.7720767 | 0.34703239 | 0.20811555 | 0.1717565 | 0.17806751 | 0.17167037 | 0.32199906 |
| 1001–2000 | 1000 | 0.049622146 | 9.6324703e-05 | 7.9633963e-05 | 0.4733347 | 0.13581835 | 0.045801565 | 0.027354875 | 0.033615719 | 0.021717942 | 0.10213595 |
| 2001–3000 | 1000 | 0.041333692 | 7.9611763e-05 | 5.415643e-05 | 0.39041038 | 0.11907534 | 0.037202714 | 0.021793154 | 0.027958305 | 0.016621653 | 0.079756169 |
| 3001–4000 | 1000 | 0.034177222 | 5.4128967e-05 | 2.7447924e-05 | 0.33064108 | 0.10586644 | 0.029280207 | 0.016900214 | 0.022316833 | 0.012684208 | 0.064152437 |
| 4001–5000 | 1000 | 0.027508972 | 2.7423332e-05 | 7.4184673e-06 | 0.28080045 | 0.091236797 | 0.022487658 | 0.012775284 | 0.017427572 | 0.0086023639 | 0.049022983 |
| 5001–6000 | 1000 | 0.023354871 | 7.4040296e-06 | 7.5943399e-12 | 0.21002048 | 0.082437849 | 0.018329856 | 0.0099768201 | 0.014262976 | 0.0062352565 | 0.040615244 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 6000 | 0.064231345 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 100 | 0.20939 | True |
| 1001–2000 | 100 | 0.049621 | True |
| 2001–3000 | 100 | 0.041333 | True |
| 3001–4000 | 100 | 0.034178 | True |
| 4001–5000 | 100 | 0.027508 | True |
| 5001–6000 | 100 | 0.023359 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 2000 | 0.029458644 | 100 |
| 4000 | 0.016519147 | 100 |
| 6000 | 0.013541479 | 100 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 6000 | 0 | 4.5922772e+10 | 32920820224 | 45924939264 |
| flow_loss.base | 6000 | 0 | 0.14691119 | 0.041800608 | 1.2171005 |
| flow_loss.left_arm | 6000 | 0 | 0.043426141 | 0.0043889388 | 1.0452187 |
| flow_loss.left_gripper | 6000 | 0 | 0.039588632 | 0.003571067 | 1.1386292 |
| flow_loss.right_arm | 6000 | 0 | 0.048941486 | 0.0063680554 | 1.0582635 |
| flow_loss.right_gripper | 6000 | 0 | 0.10961364 | 0.0060866014 | 2.1664817 |
| flow_loss.torso | 6000 | 0 | 0.060202926 | 0.0070021558 | 1.0918462 |
| flow_loss.total | 6000 | 0 | 0.064231345 | 0.013844822 | 1.0951674 |
| global_gradient_norm | 6000 | 0 | 0.4095473 | 0.071504645 | 2.5879011 |
| gradient_norms.action_head.action_decoder.layer1.W | 6000 | 0 | 0.13132249 | 0.031311933 | 0.45347995 |
| gradient_norms.action_head.action_encoder.W1.W | 6000 | 0 | 0.02908277 | 0.0011441023 | 0.10421495 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 6000 | 0 | 0.0097206698 | 0.0037769696 | 0.033214837 |
| gradient_norms.action_head.position_embedding.weight | 6000 | 0 | 0.0059302198 | 0.00030434653 | 0.049563106 |
| gradient_norms.action_head.state_encoder.layer1.W | 6000 | 0 | 0.017578843 | 4.4890643e-05 | 0.067657784 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 6000 | 0 | 0.0007729196 | 5.3242708e-05 | 0.0073295352 |
| gradient_norms.action_head.vlln.weight | 6000 | 0 | 0.0012672194 | 0.00019144165 | 0.010360044 |
| lr | 6000 | 0 | 5e-05 | 0 | 0.0001 |
| lr_used | 6000 | 0 | 5e-05 | 0 | 0.0001 |
| samples_per_second | 6000 | 0 | 27.4361 | 1.0702104 | 32.243368 |
| step_seconds | 6000 | 0 | 2.3799314 | 1.9849043 | 59.801323 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/step004000/checkpoint |
| 2000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/step002000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train005__step006000 | c76ce70ed9fe | paused | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train005__step004000 | 057f2aa69d70 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train005__step006000 | 1fe7757ed01c | complete | 4 | 0 | 不适用（阶段诊断 · 工程冒烟，不入科研分母） |
| b1k2026__v0__v00__train005__step006000 | 2d6edd39bc03 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train005__step006000 | 77823d6fe972 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train005__step006000 | e041099486c7 | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train005__step002000 | a1eadc3edb32 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train005__step006000 | 37f2a230b455 | complete | 4 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train005__step006000 | da7c36740382 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |

作业 c76ce70ed9fe，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 1fe7757ed01c，阶段诊断 · 工程冒烟，不入科研分母：成功 0/4 有效；无效 0；未到达 0。


作业 2d6edd39bc03，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 e041099486c7，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 37f2a230b455，阶段诊断（非完整任务成绩）：成功 0/4 有效；无效 0；未到达 0。


作业 da7c36740382，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005/baseline/events/f98945b204c11b10d3e4-84c3f69fdc34/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005/baseline/events/f98945b204c11b10d3e4-84c3f69fdc34/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v00__train005/baseline/events/f98945b204c11b10d3e4-84c3f69fdc34/recorded/logs/train.log)
