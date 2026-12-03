# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train008 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 12000 |
| 目标步数 | 12000 |
| 归档事件 | 08d9ac1db060e30f701d-76fe54353441 |
| 归档时间 | 2026-12-02T23:50:26.551732+00:00 |
| 训练备注 | V0.0 / 通用N1.7：仅抓袋阶段训练，验证去除其他阶段干扰后的抓取能力 |
| 源码摘要 | 068b2d31b915a1692564e65e5c074fd8424f11ca7d003359ec07580ef47ccda9 |
| 初始权重/续训 | {"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 6000, "batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "checkpoint_policy": {"mode": "steps", "steps": [9000, 12000]}, "dataset_cursor": "retain", "gpus": [0], "learning_rate": 1e-05, "notes": "V0.0 / 抓袋专项：继承原6k完整状态，恒定低学习率续训至12k", "optimizer": "retain", "parent_batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step006000/checkpoint", "parent_checkpoint_sha256": "7c7fc07a1db6c09bd329b3dfab44a9aa2c4c981e572dbc266377b293e79095c9", "parent_gpus": [0], "parent_job_sha256": "b8eaa5375bf31a692afea23c9a3e8bb26490c3f89fcae885e1a0af84929148db", "parent_recipe_sha256": "f351640dea6759b844b649f179810ae40eab419b229a3edace2a6bd2823f745c", "parent_step": 6000, "rng": "retain", "scheduler": "constant", "scheduler_policy": "explicit-new-phase", "storage": "in-place-v1", "training_state_sha256": {"dataset_state.json": "3598e8ca1b86fdcee2d20b21f748c8dde5893aef2f6a12a306ed1a23f88b44ae", "optimizer.pt": "c38c8dbaba2c239e32d4e4a1ca23bf55b278264c94e9168e4494ac8208688224", "rng_state.pth": "1598ff24ce8feb78b126f1de447e6f07717253c68e1b069dfd7616cc9b39410b", "scheduler.pt": "2c960d31406b345d9ea0d680e904d6145dbe0fc3b960fbf26ae378848e83ec25", "trainer_state.json": "bdbc12aa44cda5ba07607c15c48b9c7cd295f06282421a5cba49a38065ad3b84"}, "warmup_ratio": 0}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step006000/checkpoint", "sha256": "7c7fc07a1db6c09bd329b3dfab44a9aa2c4c981e572dbc266377b293e79095c9"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | False |
| enqueue | False |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 8, "gradient_accumulation_steps": 8, "learning_rate": 1e-05, "max_steps": 12000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 8 |
| global_batch_size | 8 |
| gpus | [0] |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 12000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.0 / 通用N1.7：仅抓袋阶段训练，验证去除其他阶段干扰后的抓取能力 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train008 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| stage_selection | {"execution": "continuous", "language": "task", "registry_sha256": "ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0", "stage_ids": ["task040_1967bff4ce71"]} |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "constant", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 0, "tf32": true, "use_ddp": false} |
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
| training.use_ddp | False |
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
| records | 12000 |
| first_step | 1 |
| last_step | 12000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 12000 |
| loss_first100 | 0.9956205 |
| loss_last100 | 0.013098829 |
| loss_min | 0.0063926079 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.19842918 | 0 | 9.6335067e-05 | 0.79200544 | 0.27384329 | 0.21267785 | 0.16259301 | 0.17941709 | 0.16344197 | 0.33411706 |
| 1001–2000 | 1000 | 0.041971035 | 9.6324703e-05 | 7.9633963e-05 | 0.48037888 | 0.086397575 | 0.046275446 | 0.021563666 | 0.03495414 | 0.020481327 | 0.10493334 |
| 2001–3000 | 1000 | 0.034069399 | 7.9611763e-05 | 5.415643e-05 | 0.38902012 | 0.074038893 | 0.036564936 | 0.016491536 | 0.028277663 | 0.015849223 | 0.08598614 |
| 3001–4000 | 1000 | 0.026844741 | 5.4128967e-05 | 2.7447924e-05 | 0.32797624 | 0.062244549 | 0.026896769 | 0.012436341 | 0.022511053 | 0.011723549 | 0.066753005 |
| 4001–5000 | 1000 | 0.020619206 | 2.7423332e-05 | 7.4184673e-06 | 0.27472725 | 0.051326839 | 0.019340034 | 0.0084421571 | 0.017747525 | 0.0078081741 | 0.05176512 |
| 5001–6000 | 1000 | 0.016437165 | 7.4040296e-06 | 7.5943399e-12 | 0.18608939 | 0.042958085 | 0.014650392 | 0.0062463212 | 0.014335256 | 0.0055688125 | 0.040939119 |
| 6001–7000 | 1000 | 0.016828117 | 1e-05 | 1e-05 | 0.28185966 | 0.044401713 | 0.015018116 | 0.0061426514 | 0.014534361 | 0.0055819448 | 0.04344805 |
| 7001–8000 | 1000 | 0.015381393 | 1e-05 | 1e-05 | 0.27523397 | 0.041235467 | 0.013434461 | 0.0053602584 | 0.013332351 | 0.0046469659 | 0.040832554 |
| 8001–9000 | 1000 | 0.014420075 | 1e-05 | 1e-05 | 0.26844335 | 0.039750814 | 0.012437945 | 0.0047751737 | 0.012405402 | 0.0039711167 | 0.038422349 |
| 9001–10000 | 1000 | 0.013679293 | 1e-05 | 1e-05 | 0.26905 | 0.03767986 | 0.011739928 | 0.0043730114 | 0.011803114 | 0.0037233791 | 0.037668187 |
| 10001–11000 | 1000 | 0.012961598 | 1e-05 | 1e-05 | 0.26665464 | 0.036642328 | 0.011004219 | 0.0038991267 | 0.011025475 | 0.0034020888 | 0.036298596 |
| 11001–12000 | 1000 | 0.012691315 | 1e-05 | 1e-05 | 0.26867572 | 0.035433315 | 0.010743902 | 0.0038980854 | 0.010955097 | 0.0032357586 | 0.035416663 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 12000 | 0.035361043 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 100 | 0.198428 | True |
| 1001–2000 | 100 | 0.041971 | True |
| 2001–3000 | 100 | 0.03407 | True |
| 3001–4000 | 100 | 0.026843 | True |
| 4001–5000 | 100 | 0.020619 | True |
| 5001–6000 | 100 | 0.016436 | True |
| 6001–7000 | 100 | 0.016828 | True |
| 7001–8000 | 100 | 0.01538 | True |
| 8001–9000 | 100 | 0.014421 | True |
| 9001–10000 | 100 | 0.01368 | True |
| 10001–11000 | 100 | 0.012962 | True |
| 11001–12000 | 100 | 0.012693 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 12000 | 0 | 3.6928906e+10 | 32050391040 | 36937095680 |
| flow_loss.base | 12000 | 0 | 0.068829394 | 0.014543623 | 1.1067062 |
| flow_loss.left_arm | 12000 | 0 | 0.021351778 | 0.0017010358 | 1.0462322 |
| flow_loss.left_gripper | 12000 | 0 | 0.020786192 | 0.0014271587 | 1.0865498 |
| flow_loss.right_arm | 12000 | 0 | 0.030941544 | 0.0039751 | 1.0688671 |
| flow_loss.right_gripper | 12000 | 0 | 0.076381682 | 0.0037880666 | 2.125747 |
| flow_loss.torso | 12000 | 0 | 0.035898667 | 0.0034070741 | 1.10305 |
| flow_loss.total | 12000 | 0 | 0.035361043 | 0.0063926079 | 1.0947592 |
| global_gradient_norm | 12000 | 0 | 0.34000955 | 0.09091372 | 2.693135 |
| gradient_norms.action_head.action_decoder.layer1.W | 12000 | 0 | 0.10998812 | 0.026807802 | 0.45558581 |
| gradient_norms.action_head.action_encoder.W1.W | 12000 | 0 | 0.024645195 | 0.0013563833 | 0.094370194 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 12000 | 0 | 0.0078855659 | 0.0027543649 | 0.030419096 |
| gradient_norms.action_head.position_embedding.weight | 12000 | 0 | 0.0040763084 | 0.00035061772 | 0.051339794 |
| gradient_norms.action_head.state_encoder.layer1.W | 12000 | 0 | 0.016743368 | 8.7397973e-05 | 0.26842824 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 12000 | 0 | 0.00073473481 | 6.3314124e-05 | 0.010524881 |
| gradient_norms.action_head.vlln.weight | 12000 | 0 | 0.0013490867 | 0.00019964454 | 0.017046137 |
| lr | 12000 | 0 | 3e-05 | 0 | 0.0001 |
| lr_used | 12000 | 0 | 3e-05 | 0 | 0.0001 |
| samples_per_second | 12000 | 0 | 24.098958 | 0.70890308 | 27.584941 |
| step_seconds | 12000 | 0 | 3.3809751 | 2.3201065 | 90.280324 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step012000/checkpoint |
| 9000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step009000/checkpoint |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step004000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train008__step012000 | 8aded4481097 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step006000 | 7001c486b01e | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |

作业 8aded4481097，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 7001c486b01e，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](events/08d9ac1db060e30f701d-76fe54353441/MANIFEST.json)
- [工作台原始快照](events/08d9ac1db060e30f701d-76fe54353441/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](events/08d9ac1db060e30f701d-76fe54353441/recorded/logs/train.log)
