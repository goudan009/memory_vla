# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v01__train001 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 20000 |
| 目标步数 | 20000 |
| 归档事件 | db593d17c5e70165be7e-e0c3cbf18783 |
| 归档时间 | 2026-12-05T11:29:22.572524+00:00 |
| 训练备注 | V0.1 / 原通用N1.7：同008抓袋数据与配方，真实几何零初始化残差20k对照 |
| 源码摘要 | 3964519a0e685fc77f2fd2fd978253644a37d9f606ec7f915de5ec1947b937a2 |
| 初始权重/续训 | {"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v01__train001__preflight001 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| calibration_decision | {"path": "/nvme3/projects/memory_vla/outputs/artifact-f7a9692811a91cd9fa4571c6/calibration-decision-v090.json", "sha256": "5675b97048c6a1ca4e5b962e05b0c2ac8e395cfeeed557757f28de86906c817c"} |
| checkpoint_steps | [4000, 6000, 12000, 20000] |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | False |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 1e-05, "max_steps": 20000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 1 |
| geometry_acceptance | {"inputs": {"path": "/nvme3/projects/memory_vla/outputs/geometry-v088-inputs-a02/receipt.json", "sha256": "bffa9d44d2fb7e13f1ebf7e597483d3870a584ba8d1acc1ba69f547721f83749"}, "model": {"path": "/nvme3/projects/memory_vla/outputs/geometry-v088-model-a04/receipt.json", "sha256": "f1c1095904b319b5a1d3e56336830e1718fadc66e559eff993f7ece8cae47e38"}, "runtime_source": "/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/b2d309eb243ba147f41a71eaa3f6e27bea569024d1acc4921e664b336f74ae84", "train_job": {"path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/job.json", "sha256": "a354dfd9a3a02ceef314c2e5fcd83301ceafc5326848de9cad2ad07118a6cf77"}} |
| global_batch_size | 16 |
| gpus | [2, 3] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| kinematic_geometry | {"overlay": "/nvme3/projects/memory_vla/outputs/geometry-v087-native-c3d2300", "reference": {"path": "/nvme3/projects/memory_vla/outputs/artifact-93a57250ac2dff277e971e07/geometry-manifest.json", "sha256": "d5e06dfcf29bfb7c0adf7ef966710375354b3ac9c62ef320b13ca33610b72f5e"}} |
| learning_rate | 1e-05 |
| max_steps | 20000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.1 / 原通用N1.7：同008抓袋数据与配方，真实几何零初始化残差20k对照 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v01__train001 |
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
| version | V_0_1 |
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
| loss_first100 | 1.0180957 |
| loss_last100 | 0.015523945 |
| loss_min | 0.007995496 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.31339142 | 1e-05 | 1e-05 | 1.5788234 | 0.45062673 | 0.32738282 | 0.26221858 | 0.28927768 | 0.26898856 | 0.41712865 |
| 1001–2000 | 1000 | 0.057362374 | 1e-05 | 1e-05 | 1.3630678 | 0.10777199 | 0.063841243 | 0.035367327 | 0.048851151 | 0.034776107 | 0.11634821 |
| 2001–3000 | 1000 | 0.042054931 | 1e-05 | 1e-05 | 1.0858533 | 0.085384667 | 0.047092026 | 0.023104619 | 0.035105528 | 0.022373355 | 0.092896923 |
| 3001–4000 | 1000 | 0.036170526 | 1e-05 | 1e-05 | 0.96672303 | 0.076075001 | 0.039299202 | 0.01926417 | 0.030391347 | 0.018644826 | 0.080266844 |
| 4001–5000 | 1000 | 0.032522891 | 1e-05 | 1e-05 | 0.89010646 | 0.071292952 | 0.034424396 | 0.016487997 | 0.027140296 | 0.016218758 | 0.074833239 |
| 5001–6000 | 1000 | 0.029497069 | 1e-05 | 1e-05 | 0.81557233 | 0.065961184 | 0.030438102 | 0.014638657 | 0.024944589 | 0.014251473 | 0.067462437 |
| 6001–7000 | 1000 | 0.027153105 | 1e-05 | 1e-05 | 0.78393913 | 0.062679561 | 0.027362915 | 0.0129067 | 0.022737665 | 0.012273485 | 0.065247024 |
| 7001–8000 | 1000 | 0.025517134 | 1e-05 | 1e-05 | 0.69572608 | 0.059098838 | 0.024930491 | 0.012212826 | 0.021706464 | 0.011502485 | 0.060938093 |
| 8001–9000 | 1000 | 0.023698585 | 1e-05 | 1e-05 | 0.66354966 | 0.056644555 | 0.022944835 | 0.010804323 | 0.020100755 | 0.010098284 | 0.05692061 |
| 9001–10000 | 1000 | 0.023572955 | 1e-05 | 1e-05 | 0.62564116 | 0.055015935 | 0.023065013 | 0.011053621 | 0.020212267 | 0.010162745 | 0.055846146 |
| 10001–11000 | 1000 | 0.021694497 | 1e-05 | 1e-05 | 0.58068112 | 0.052501924 | 0.020446493 | 0.0097918004 | 0.018452462 | 0.0089234629 | 0.053048384 |
| 11001–12000 | 1000 | 0.021394493 | 1e-05 | 1e-05 | 0.55767027 | 0.050389667 | 0.02004476 | 0.0099294868 | 0.018420968 | 0.009049353 | 0.05322276 |
| 12001–13000 | 1000 | 0.020300351 | 1e-05 | 1e-05 | 0.51646544 | 0.048212615 | 0.019051393 | 0.0091077033 | 0.017487938 | 0.0084048438 | 0.051490324 |
| 13001–14000 | 1000 | 0.020135444 | 1e-05 | 1e-05 | 0.51585149 | 0.047825467 | 0.018878805 | 0.0091817511 | 0.017260395 | 0.0085750996 | 0.050453469 |
| 14001–15000 | 1000 | 0.019107204 | 1e-05 | 1e-05 | 0.48310316 | 0.044974576 | 0.017798311 | 0.0087286137 | 0.016564553 | 0.008013648 | 0.048282898 |
| 15001–16000 | 1000 | 0.018494023 | 1e-05 | 1e-05 | 0.46091226 | 0.044140517 | 0.016888477 | 0.0083000438 | 0.016113309 | 0.0076284983 | 0.046865102 |
| 16001–17000 | 1000 | 0.017767037 | 1e-05 | 1e-05 | 0.44990847 | 0.042767683 | 0.01634203 | 0.0079210064 | 0.015443387 | 0.0071784389 | 0.044241481 |
| 17001–18000 | 1000 | 0.017749383 | 1e-05 | 1e-05 | 0.43907788 | 0.042256711 | 0.016083342 | 0.0080528642 | 0.015567359 | 0.0072264726 | 0.044564275 |
| 18001–19000 | 1000 | 0.016942212 | 1e-05 | 1e-05 | 0.42575813 | 0.040368609 | 0.015288931 | 0.0075793005 | 0.014805281 | 0.006915372 | 0.043801881 |
| 19001–20000 | 1000 | 0.016426964 | 1e-05 | 1e-05 | 0.40789317 | 0.039332724 | 0.015215315 | 0.007202731 | 0.014332793 | 0.0064747575 | 0.041737313 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 20000 | 0.04004763 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 100 | 0.313397 | True |
| 1001–2000 | 100 | 0.057362 | True |
| 2001–3000 | 100 | 0.042058 | True |
| 3001–4000 | 100 | 0.036171 | True |
| 4001–5000 | 100 | 0.032525 | True |
| 5001–6000 | 100 | 0.029501 | True |
| 6001–7000 | 100 | 0.027148 | True |
| 7001–8000 | 100 | 0.025512 | True |
| 8001–9000 | 100 | 0.023697 | True |
| 9001–10000 | 100 | 0.023574 | True |
| 10001–11000 | 100 | 0.021695 | True |
| 11001–12000 | 100 | 0.021399 | True |
| 12001–13000 | 100 | 0.020295 | True |
| 13001–14000 | 100 | 0.02014 | True |
| 14001–15000 | 100 | 0.01911 | True |
| 15001–16000 | 100 | 0.018492 | True |
| 16001–17000 | 100 | 0.017769 | True |
| 17001–18000 | 100 | 0.01775 | True |
| 18001–19000 | 100 | 0.016941 | True |
| 19001–20000 | 100 | 0.016423 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 20000 | 0 | 4.3505765e+10 | 38562391552 | 43506012160 |
| flow_loss.base | 20000 | 0 | 0.077166095 | 0.014875238 | 1.1604122 |
| flow_loss.left_arm | 20000 | 0 | 0.025192706 | 0.002508021 | 1.0659232 |
| flow_loss.left_gripper | 20000 | 0 | 0.024884001 | 0.0017967311 | 1.1571388 |
| flow_loss.right_arm | 20000 | 0 | 0.035245809 | 0.004820325 | 1.1135378 |
| flow_loss.right_gripper | 20000 | 0 | 0.078279803 | 0.0044564543 | 2.1287946 |
| flow_loss.torso | 20000 | 0 | 0.040840945 | 0.0045415268 | 1.1044378 |
| flow_loss.total | 20000 | 0 | 0.04004763 | 0.007995496 | 1.0984963 |
| global_gradient_norm | 20000 | 0 | 0.71531619 | 0.16590819 | 3.0580397 |
| gradient_norms.action_head.action_decoder.layer1.W | 20000 | 0 | 0.18524045 | 0.041515857 | 0.46125785 |
| gradient_norms.action_head.action_encoder.W1.W | 20000 | 0 | 0.031878812 | 0.0013289471 | 0.12248395 |
| gradient_norms.action_head.kinematic_spatial.node_in.weight | 19999 | 1 | 0.0014784798 | 3.4582613e-06 | 0.008779807 |
| gradient_norms.action_head.kinematic_spatial.out.weight | 1 | 19999 | 0.10735422 | 0.10735422 | 0.10735422 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 20000 | 0 | 0.012732324 | 0.0033935481 | 0.049392633 |
| gradient_norms.action_head.position_embedding.weight | 20000 | 0 | 0.014329419 | 0.00040948502 | 0.094396017 |
| gradient_norms.action_head.state_encoder.layer1.W | 20000 | 0 | 0.031263744 | 6.8582332e-05 | 0.39083582 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 20000 | 0 | 0.00094781864 | 9.786569e-05 | 0.0073014139 |
| gradient_norms.action_head.vlln.weight | 20000 | 0 | 0.002218976 | 0.00025477499 | 0.011254866 |
| lr | 20000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| lr_used | 20000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| samples_per_second | 20000 | 0 | 41.703323 | 0.7545774 | 47.609489 |
| step_seconds | 20000 | 0 | 1.7822515 | 1.3331594 | 84.951164 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 20000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001/step020000/checkpoint |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001/step012000/checkpoint |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001/step004000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v01__train001/baseline/events/db593d17c5e70165be7e-e0c3cbf18783/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v01__train001/baseline/events/db593d17c5e70165be7e-e0c3cbf18783/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v01__train001/baseline/events/db593d17c5e70165be7e-e0c3cbf18783/recorded/logs/train.log)
