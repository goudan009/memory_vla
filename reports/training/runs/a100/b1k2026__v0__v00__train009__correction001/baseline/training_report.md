# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train009__correction001 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 40000 |
| 目标步数 | 40000 |
| 归档事件 | 9d423514cf616c4266e1-7066b117040b |
| 归档时间 | 2026-12-03T20:15:21.763941+00:00 |
| 训练备注 | V0.0 / N1.7：通用GR00T N1.7独立重训，Task40全量随机采样，20000步 |
| 源码摘要 | 996c698b785a9f8a8b20eb4fe1aa475108abfe78559fe1e9a49eef07b53779fb |
| 初始权重/续训 | {"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 20000, "batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "checkpoint_policy": {"mode": "steps", "steps": [25000, 30000, 40000]}, "correction_id": "correction001", "cursor_parent_world": 2, "dataset_cursor": "merge-or-partition-original-streams", "gpus": [3], "learning_rate": 1e-05, "notes": "V0.0 / N1.7：009原20k低学习率纠正，保留Adam与采样游标；plan-v061/train009-low-lr", "optimizer": "retain", "parent_batch": {"accumulation": 4, "effective": 64, "microbatch": 8, "world_size": 2}, "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "parent_checkpoint_sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8", "parent_gpus": [0, 1], "parent_job_path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/job.json", "parent_job_sha256": "de1175fbef53c582bf20053f11f9265d7b7900aff288be30a88cae621ed60d1d", "parent_recipe_sha256": "e575fd7b28e88676224b3a91fd697fea0e14eefdb449b7d2be8c802038d6ce7b", "parent_step": 20000, "rng": "parent-rank-modulo", "scheduler": "constant", "scheduler_policy": "explicit-new-phase", "storage": "correction-v1", "topology_policy": "elastic-cursor-v1", "training_state_sha256": {"dataset_state_rank0.json": "869933b4d70250ea37849c343c7765f95fc7f2ebe7cdeb0e318d837a3660fec5", "dataset_state_rank1.json": "376b658e579b77a8f8990c1487a4a6141093d2958444e9509990a7fe68062664", "optimizer.pt": "58a5e90de764a249939849c1b22d3d1b627e8ef5e8d441c72cf47091eacdfa91", "rng_state_0.pth": "3d4243dd2375af3135ceba63154b0a5eb2389ef0b50a32b3aa4d4607797937af", "rng_state_1.pth": "2eddac62fb389280b2f968fb389b2f020ab611a61dfccd6ee5e86c05eb9e3a59", "scheduler.pt": "7fa802a80def971b73ec74284a6aa44d0b2ea101bd38ed41a3b1c1a0b4001f00", "trainer_state.json": "02b89cb8b1ac298fcdd29881b3a0cf39c65c3eab629deb0aaa69efa7f051e5a1"}, "warmup_ratio": 0}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8"} |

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
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 8, "gradient_accumulation_steps": 8, "learning_rate": 1e-05, "max_steps": 40000, "num_shards_per_epoch": 100000, "save_steps": 5000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 9 |
| global_batch_size | 8 |
| gpus | [3] |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 40000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.0 / N1.7：通用GR00T N1.7独立重训，Task40全量随机采样，20000步 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train009 |
| sampling_mode | global_random |
| sampling_phase | 0 |
| save_steps | 5000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "constant", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 0, "tf32": true, "use_ddp": false} |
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
| records | 20000 |
| first_step | 20001 |
| last_step | 40000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 20000 |
| loss_first100 | 0.015016229 |
| loss_last100 | 0.013098349 |
| loss_min | 0.0068491127 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20001–21000 | 1000 | 0.015103024 | 1e-05 | 1e-05 | 0.15753958 | 0.065010888 | 0.0090679579 | 0.00445116 | 0.0079926566 | 0.0012731381 | 0.027685208 |
| 21001–22000 | 1000 | 0.015263964 | 1e-05 | 1e-05 | 0.16047367 | 0.065439246 | 0.0092549164 | 0.0042582379 | 0.0081784608 | 0.0013414892 | 0.029335382 |
| 22001–23000 | 1000 | 0.01523397 | 1e-05 | 1e-05 | 0.15831346 | 0.065610816 | 0.0089904303 | 0.0043105939 | 0.007949351 | 0.0012791249 | 0.030488397 |
| 23001–24000 | 1000 | 0.015173856 | 1e-05 | 1e-05 | 0.16094073 | 0.065224544 | 0.0090278702 | 0.0043276559 | 0.0080796129 | 0.0012717994 | 0.029090895 |
| 24001–25000 | 1000 | 0.014659419 | 1e-05 | 1e-05 | 0.15966689 | 0.063554088 | 0.0088153144 | 0.0041047246 | 0.0078221022 | 0.0012053722 | 0.026549959 |
| 25001–26000 | 1000 | 0.014988022 | 1e-05 | 1e-05 | 0.16307274 | 0.06416566 | 0.0088696214 | 0.0042763493 | 0.0081830942 | 0.0013342247 | 0.028198703 |
| 26001–27000 | 1000 | 0.014650506 | 1e-05 | 1e-05 | 0.16267419 | 0.063501528 | 0.0086019259 | 0.0041689901 | 0.0078118741 | 0.0012252989 | 0.026958003 |
| 27001–28000 | 1000 | 0.014491049 | 1e-05 | 1e-05 | 0.16108526 | 0.063397036 | 0.0082889933 | 0.00403495 | 0.0077122043 | 0.0011103046 | 0.026606651 |
| 28001–29000 | 1000 | 0.01432818 | 1e-05 | 1e-05 | 0.16454411 | 0.062343991 | 0.0083637454 | 0.0039431706 | 0.0075673724 | 0.0011166462 | 0.02737075 |
| 29001–30000 | 1000 | 0.014431491 | 1e-05 | 1e-05 | 0.16488581 | 0.061747964 | 0.0085733176 | 0.0041401168 | 0.007762192 | 0.001197986 | 0.027872979 |
| 30001–31000 | 1000 | 0.014102565 | 1e-05 | 1e-05 | 0.16495314 | 0.0615095 | 0.008212091 | 0.0039647673 | 0.0074903903 | 0.0010695175 | 0.025726514 |
| 31001–32000 | 1000 | 0.014043345 | 1e-05 | 1e-05 | 0.16744458 | 0.061038799 | 0.0080312426 | 0.0039321669 | 0.0074468299 | 0.0010993117 | 0.027003288 |
| 32001–33000 | 1000 | 0.014018207 | 1e-05 | 1e-05 | 0.16223325 | 0.061021861 | 0.0079604987 | 0.0038918434 | 0.0074429963 | 0.0011679839 | 0.026999323 |
| 33001–34000 | 1000 | 0.014093915 | 1e-05 | 1e-05 | 0.16808171 | 0.060734687 | 0.0080643278 | 0.0040255452 | 0.0075558182 | 0.0011422157 | 0.027486923 |
| 34001–35000 | 1000 | 0.01398849 | 1e-05 | 1e-05 | 0.16796105 | 0.060362013 | 0.0081597333 | 0.0039438375 | 0.0074842701 | 0.0011449138 | 0.026868629 |
| 35001–36000 | 1000 | 0.013675912 | 1e-05 | 1e-05 | 0.16562824 | 0.059903248 | 0.0076666722 | 0.0036913844 | 0.0072633838 | 0.0010478225 | 0.026438335 |
| 36001–37000 | 1000 | 0.01378702 | 1e-05 | 1e-05 | 0.16712005 | 0.059876723 | 0.0079117071 | 0.0039887053 | 0.0073293558 | 0.0010553158 | 0.025542721 |
| 37001–38000 | 1000 | 0.01356806 | 1e-05 | 1e-05 | 0.16814691 | 0.059570472 | 0.0076724941 | 0.0037967767 | 0.0072202276 | 0.0011094543 | 0.024435502 |
| 38001–39000 | 1000 | 0.013517013 | 1e-05 | 1e-05 | 0.1668194 | 0.059071604 | 0.0074891749 | 0.0037828666 | 0.0072940723 | 0.0009799155 | 0.02520129 |
| 39001–40000 | 1000 | 0.013500666 | 1e-05 | 1e-05 | 0.16885589 | 0.058758646 | 0.0076495785 | 0.0037423498 | 0.007185394 | 0.0010561734 | 0.026090682 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 20000 | 0.014330934 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 20001–21000 | 100 | 0.015097 | True |
| 21001–22000 | 100 | 0.015265 | True |
| 22001–23000 | 100 | 0.015234 | True |
| 23001–24000 | 100 | 0.015177 | True |
| 24001–25000 | 100 | 0.014665 | True |
| 25001–26000 | 100 | 0.014992 | True |
| 26001–27000 | 100 | 0.014651 | True |
| 27001–28000 | 100 | 0.014497 | True |
| 28001–29000 | 100 | 0.014328 | True |
| 29001–30000 | 100 | 0.014431 | True |
| 30001–31000 | 100 | 0.014102 | True |
| 31001–32000 | 100 | 0.014045 | True |
| 32001–33000 | 100 | 0.014019 | True |
| 33001–34000 | 100 | 0.0141 | True |
| 34001–35000 | 100 | 0.013992 | True |
| 35001–36000 | 100 | 0.013678 | True |
| 36001–37000 | 100 | 0.01379 | True |
| 37001–38000 | 100 | 0.013565 | True |
| 38001–39000 | 100 | 0.013517 | True |
| 39001–40000 | 100 | 0.013503 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 20000 | 0 | 3.692153e+10 | 36921530368 | 36921530368 |
| flow_loss.base | 20000 | 0 | 0.062092166 | 0.025460762 | 0.12005355 |
| flow_loss.left_arm | 20000 | 0 | 0.0040388096 | 0.00076017835 | 0.026518515 |
| flow_loss.left_gripper | 20000 | 0 | 0.0011614004 | 0.00036421214 | 0.029101163 |
| flow_loss.right_arm | 20000 | 0 | 0.0076385829 | 0.0017207192 | 0.034383625 |
| flow_loss.right_gripper | 20000 | 0 | 0.027097507 | 0.0013047348 | 0.2368329 |
| flow_loss.torso | 20000 | 0 | 0.0083335807 | 0.001880754 | 0.075784326 |
| flow_loss.total | 20000 | 0 | 0.014330934 | 0.0068491127 | 0.039333564 |
| global_gradient_norm | 20000 | 0 | 0.16402203 | 0.0797536 | 0.35206968 |
| gradient_norms.action_head.action_decoder.layer1.W | 20000 | 0 | 0.034867087 | 0.017566934 | 0.073272698 |
| gradient_norms.action_head.action_encoder.W1.W | 20000 | 0 | 0.01413487 | 0.0057664365 | 0.070922166 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 20000 | 0 | 0.0052381299 | 0.0020710558 | 0.028865848 |
| gradient_norms.action_head.position_embedding.weight | 20000 | 0 | 0.00049154561 | 8.7238404e-05 | 0.0078987721 |
| gradient_norms.action_head.state_encoder.layer1.W | 20000 | 0 | 0.017094361 | 0.0044518439 | 0.21879447 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 20000 | 0 | 0.00060160098 | 2.8275483e-05 | 0.0055116792 |
| gradient_norms.action_head.vlln.weight | 20000 | 0 | 0.00094685968 | 0.00032228776 | 0.0061701369 |
| lr | 20000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| lr_used | 20000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| samples_per_second | 20000 | 0 | 23.631735 | 0.34608425 | 27.002181 |
| step_seconds | 20000 | 0 | 2.778127 | 2.3701789 | 184.92607 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 40000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/correction001/step040000/checkpoint |
| 30000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/correction001/step030000/checkpoint |
| 25000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/correction001/step025000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009__correction001/baseline/events/9d423514cf616c4266e1-7066b117040b/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009__correction001/baseline/events/9d423514cf616c4266e1-7066b117040b/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v00__train009__correction001/baseline/events/9d423514cf616c4266e1-7066b117040b/recorded/logs/train.log)
