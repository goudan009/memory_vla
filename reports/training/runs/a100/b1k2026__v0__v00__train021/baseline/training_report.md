# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train021 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 20000 |
| 目标步数 | 20000 |
| 归档事件 | 873bc78798a59183853d-d5abfa6ebe5e |
| 归档时间 | 2026-12-06T04:08:51.396582+00:00 |
| 训练备注 | V0.0 / 原通用N1.7：严格匹配V0.1抓袋20k，仅去除几何残差 |
| 源码摘要 | 22893e222c246b1ed4383dbf5320133f8b0f9ac3d00c38a541e0ed90a23b6341 |
| 初始权重/续训 | {"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train021__preflight001 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| checkpoint_steps | [4000, 6000, 12000, 20000] |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| depends_on | ["b1k2026__v0__v00__train002"] |
| effective_batch | 64 |
| engineering_only | False |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 1e-05, "max_steps": 20000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 21 |
| global_batch_size | 16 |
| gpus | [0, 1] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 20000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.0 / 原通用N1.7：严格匹配V0.1抓袋20k，仅去除几何残差 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| paired_baseline | v01-train001-20k-v096 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train021 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| stage_selection | {"execution": "continuous", "language": "task", "registry_sha256": "ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0", "stage_ids": ["task040_1967bff4ce71"]} |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "constant", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 0, "tf32": true, "use_ddp": true} |
| training.bf16 | True |
| training.eval_strategy | no |
| training.fp16 | False |
| training.logging_steps | 10 |
| training.lr_scheduler_type | constant |
| training.max_grad_norm | 1 |
| training.optim | adamw_torch_fused |
| training.save_only_model | False |
| training.save_total_limit | 0 |
| training.tf32 | True |
| training.use_ddp | True |
| tune_diffusion_model | True |
| tune_llm | False |
| tune_projector | True |
| tune_visual | False |
| version | V_0_0 |
| video_backend | torchcodec |
| warmup_ratio | 0 |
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
| records | 20000 |
| first_step | 1 |
| last_step | 20000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 20000 |
| loss_first100 | 1.0190859 |
| loss_last100 | 0.016845114 |
| loss_min | 0.0096443985 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.32417238 | 1e-05 | 1e-05 | 1.5905701 | 0.47419298 | 0.33605378 | 0.26953746 | 0.29900648 | 0.27778895 | 0.4315743 |
| 1001–2000 | 1000 | 0.066689693 | 1e-05 | 1e-05 | 1.6157982 | 0.11889669 | 0.073715181 | 0.044187669 | 0.05768103 | 0.043951581 | 0.12527966 |
| 2001–3000 | 1000 | 0.050211663 | 1e-05 | 1e-05 | 1.3837692 | 0.094290396 | 0.055375195 | 0.030953134 | 0.042903959 | 0.030543578 | 0.10295306 |
| 3001–4000 | 1000 | 0.043355867 | 1e-05 | 1e-05 | 1.2130429 | 0.083385586 | 0.04679181 | 0.026194753 | 0.037460623 | 0.025799182 | 0.08847413 |
| 4001–5000 | 1000 | 0.039117569 | 1e-05 | 1e-05 | 1.1011272 | 0.077724123 | 0.041237298 | 0.022978969 | 0.033608835 | 0.022825536 | 0.08264237 |
| 5001–6000 | 1000 | 0.035595551 | 1e-05 | 1e-05 | 0.99434699 | 0.071945621 | 0.036815761 | 0.020642967 | 0.030843142 | 0.020405882 | 0.07478912 |
| 6001–7000 | 1000 | 0.033008431 | 1e-05 | 1e-05 | 0.91254094 | 0.068457234 | 0.033496559 | 0.018702516 | 0.028397409 | 0.018422692 | 0.071713815 |
| 7001–8000 | 1000 | 0.031127971 | 1e-05 | 1e-05 | 0.84277923 | 0.064540075 | 0.030667642 | 0.017811001 | 0.027178085 | 0.017264577 | 0.06746435 |
| 8001–9000 | 1000 | 0.029065844 | 1e-05 | 1e-05 | 0.79483779 | 0.061829419 | 0.028415431 | 0.016291311 | 0.025288535 | 0.0156473 | 0.062658209 |
| 9001–10000 | 1000 | 0.02879163 | 1e-05 | 1e-05 | 0.77115521 | 0.059922617 | 0.028163851 | 0.016366135 | 0.025369867 | 0.015736473 | 0.061895734 |
| 10001–11000 | 1000 | 0.026806118 | 1e-05 | 1e-05 | 0.71458592 | 0.057115906 | 0.025771077 | 0.015059081 | 0.023387233 | 0.014309865 | 0.058674621 |
| 11001–12000 | 1000 | 0.026286984 | 1e-05 | 1e-05 | 0.68951207 | 0.055123871 | 0.025136146 | 0.014967903 | 0.023125596 | 0.014186362 | 0.057843581 |
| 12001–13000 | 1000 | 0.025036963 | 1e-05 | 1e-05 | 0.65219306 | 0.052815349 | 0.02404132 | 0.014028491 | 0.022103128 | 0.013443863 | 0.054873633 |
| 13001–14000 | 1000 | 0.02461378 | 1e-05 | 1e-05 | 0.63975749 | 0.051685578 | 0.023528851 | 0.013996914 | 0.02160558 | 0.013255853 | 0.054471489 |
| 14001–15000 | 1000 | 0.023499981 | 1e-05 | 1e-05 | 0.61051052 | 0.049096327 | 0.022174744 | 0.01328382 | 0.020862578 | 0.012675795 | 0.052811035 |
| 15001–16000 | 1000 | 0.022560264 | 1e-05 | 1e-05 | 0.58181882 | 0.047728358 | 0.021299387 | 0.01264429 | 0.020069445 | 0.012047506 | 0.049459813 |
| 16001–17000 | 1000 | 0.021428595 | 1e-05 | 1e-05 | 0.56612336 | 0.046047626 | 0.020053472 | 0.011855872 | 0.018942335 | 0.011214098 | 0.04769938 |
| 17001–18000 | 1000 | 0.020953067 | 1e-05 | 1e-05 | 0.55773564 | 0.044818701 | 0.019754826 | 0.011404886 | 0.018622126 | 0.010694168 | 0.047561878 |
| 18001–19000 | 1000 | 0.019369804 | 1e-05 | 1e-05 | 0.53358797 | 0.042342881 | 0.018023447 | 0.010296799 | 0.017030228 | 0.0096923 | 0.045401562 |
| 19001–20000 | 1000 | 0.018061881 | 1e-05 | 1e-05 | 0.50717329 | 0.040375701 | 0.017063989 | 0.0091345147 | 0.015823965 | 0.0083514028 | 0.042979439 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 20000 | 0.045487702 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 100 | 0.324173 | True |
| 1001–2000 | 100 | 0.066686 | True |
| 2001–3000 | 100 | 0.050211 | True |
| 3001–4000 | 100 | 0.043353 | True |
| 4001–5000 | 100 | 0.03912 | True |
| 5001–6000 | 100 | 0.035593 | True |
| 6001–7000 | 100 | 0.033014 | True |
| 7001–8000 | 100 | 0.031126 | True |
| 8001–9000 | 100 | 0.029064 | True |
| 9001–10000 | 100 | 0.028797 | True |
| 10001–11000 | 100 | 0.026809 | True |
| 11001–12000 | 100 | 0.026281 | True |
| 12001–13000 | 100 | 0.025042 | True |
| 13001–14000 | 100 | 0.024617 | True |
| 14001–15000 | 100 | 0.023501 | True |
| 15001–16000 | 100 | 0.022563 | True |
| 16001–17000 | 100 | 0.021422 | True |
| 17001–18000 | 100 | 0.020953 | True |
| 18001–19000 | 100 | 0.019373 | True |
| 19001–20000 | 100 | 0.018067 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 20000 | 0 | 4.3413186e+10 | 38527934976 | 43413430272 |
| flow_loss.base | 20000 | 0 | 0.083116752 | 0.017745412 | 1.160563 |
| flow_loss.left_arm | 20000 | 0 | 0.030516924 | 0.004767357 | 1.0659386 |
| flow_loss.left_gripper | 20000 | 0 | 0.030412848 | 0.0040604523 | 1.1591127 |
| flow_loss.right_arm | 20000 | 0 | 0.040465509 | 0.0070959407 | 1.1137588 |
| flow_loss.right_gripper | 20000 | 0 | 0.084061059 | 0.0079808962 | 2.1287946 |
| flow_loss.torso | 20000 | 0 | 0.046378988 | 0.006845898 | 1.1064627 |
| flow_loss.total | 20000 | 0 | 0.045487702 | 0.0096443985 | 1.0987015 |
| global_gradient_norm | 20000 | 0 | 0.86364829 | 0.11246581 | 3.2602563 |
| gradient_norms.action_head.action_decoder.layer1.W | 20000 | 0 | 0.26530954 | 0.061832111 | 0.45428857 |
| gradient_norms.action_head.action_encoder.W1.W | 20000 | 0 | 0.038573886 | 0.0013254496 | 0.12572677 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 20000 | 0 | 0.015879657 | 0.0046086893 | 0.060535144 |
| gradient_norms.action_head.position_embedding.weight | 20000 | 0 | 0.015380055 | 0.00040468856 | 0.09132836 |
| gradient_norms.action_head.state_encoder.layer1.W | 20000 | 0 | 0.024697888 | 6.8746231e-05 | 0.2006449 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 20000 | 0 | 0.0010383382 | 9.0442445e-05 | 0.011093649 |
| gradient_norms.action_head.vlln.weight | 20000 | 0 | 0.0023668232 | 0.00025492191 | 0.010266081 |
| lr | 20000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| lr_used | 20000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| samples_per_second | 20000 | 0 | 44.743654 | 0.81646555 | 51.288935 |
| step_seconds | 20000 | 0 | 1.6620085 | 1.2396755 | 78.384364 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 20000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train021/step020000/checkpoint |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train021/step012000/checkpoint |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train021/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train021/step004000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train021__step004000 | ac5d67d94cf6 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step020000 | c6ca0e819d1c | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step012000 | e5310f5ae0d7 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step006000 | e4bf43139c2b | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step006000 | 141ed0b14dee | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step020000 | 0f40e7c54a44 | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step004000 | 04e20fa24b72 | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step004000 | c6e56825cd9b | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step006000 | f7dba694c555 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step006000 | 0c9dfc38c288 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step004000 | 8d0658d9f084 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step012000 | b08db58f5e2a | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step020000 | 0c72f5b1d3a9 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step004000 | a3dd4b29c602 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step020000 | 49eb38a3dafb | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step020000 | 84e506b285ef | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step012000 | f20545c6ae9b | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step012000 | 0e58931c9f62 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step006000 | 5efb9088ddcf | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step004000 | 8a005491bf76 | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step012000 | a9399de20689 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step006000 | f0eb1c3ae46f | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step020000 | 960ac0f3bf30 | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train021__step012000 | c57928a401d2 | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |

作业 ac5d67d94cf6，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 c6ca0e819d1c，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 e5310f5ae0d7，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 e4bf43139c2b，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 141ed0b14dee，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 0f40e7c54a44，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 04e20fa24b72，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 c6e56825cd9b，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 f7dba694c555，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 0c9dfc38c288，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 8d0658d9f084，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 b08db58f5e2a，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 0c72f5b1d3a9，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 a3dd4b29c602，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 49eb38a3dafb，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 84e506b285ef，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 f20545c6ae9b，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 0e58931c9f62，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 5efb9088ddcf，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 8a005491bf76，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 a9399de20689，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 f0eb1c3ae46f，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 960ac0f3bf30，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 c57928a401d2，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train021/baseline/events/873bc78798a59183853d-d5abfa6ebe5e/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train021/baseline/events/873bc78798a59183853d-d5abfa6ebe5e/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v00__train021/baseline/events/873bc78798a59183853d-d5abfa6ebe5e/recorded/logs/train.log)
