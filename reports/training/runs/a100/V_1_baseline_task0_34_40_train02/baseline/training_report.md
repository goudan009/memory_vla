# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | V_1_baseline_task0_34_40_train02 |
| device | a100 |
| arm | baseline |
| status | completed |
| step | 20000 |
| 目标步数 | 20000 |
| 归档事件 | b6c7f586d8a75220400d-55f9a564b2be |
| 归档时间 | 2026-11-30T04:56:10.264431+00:00 |
| 训练备注 |  |
| 源码摘要 | a8e963f4fce5120001d78d82173b687c3a05b670147fd61fce07b1e82c53ad0e |
| 初始权重/续训 | {"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B", "label": "官方 GR00T N1.6-3B · 通用预训练", "mode": "resume", "optimizer_restored": true, "resume_checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-002000", "resume_record": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/config/web_resume_latest.json", "resume_step": 2000, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/config/ddp.json"} |

## 2. 实际训练配置

配置来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/config/ddp.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B |
| checkpoint_interval | 1000 |
| dataset | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/dataset |
| disable_early_stopping | True |
| fine_tuning_mode | action_full |
| frozen_eagle | True |
| global_decisions_max | 128 |
| global_windows_per_step | 4 |
| gpus | 0,1,2,3 |
| image_augmentation | True |
| learning_rate | 1e-05 |
| memory_conditioning | direct |
| memory_length | 64 |
| microbatch | 4 |
| original_steps | 20000 |
| seed | 42 |
| steps | 20000 |
| stop_after_step | 未记录 |
| tasks | [0, 34, 40] |
| train_episodes | 600 |
| training_protocol | memoryvla_direct_tail_v2 |
| validation_enabled | False |
| validation_episodes | 0 |
| validation_gpu | 未记录 |
| validation_interval | 500 |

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
| loss_first100 | 0.0094127553 |
| loss_last100 | 0.0060907376 |
| loss_min | 0.00017961173 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.008040785 | 未记录 | 未记录 | 0.09822938 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 1001–2000 | 1000 | 0.0074676175 | 未记录 | 未记录 | 0.084159566 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 2001–3000 | 1000 | 0.0072316369 | 未记录 | 未记录 | 0.081818723 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 3001–4000 | 1000 | 0.007173449 | 未记录 | 未记录 | 0.080101328 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 4001–5000 | 1000 | 0.0072575025 | 未记录 | 未记录 | 0.083214004 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 5001–6000 | 1000 | 0.0068913245 | 未记录 | 未记录 | 0.081553366 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 6001–7000 | 1000 | 0.0068629357 | 未记录 | 未记录 | 0.079148217 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 7001–8000 | 1000 | 0.0068495424 | 未记录 | 未记录 | 0.079883881 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 8001–9000 | 1000 | 0.0067001196 | 未记录 | 未记录 | 0.07695782 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 9001–10000 | 1000 | 0.006707372 | 未记录 | 未记录 | 0.079250437 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 10001–11000 | 1000 | 0.0066396967 | 未记录 | 未记录 | 0.078240527 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 11001–12000 | 1000 | 0.0066310337 | 未记录 | 未记录 | 0.076865952 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 12001–13000 | 1000 | 0.0065088863 | 未记录 | 未记录 | 0.07880655 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 13001–14000 | 1000 | 0.0064643293 | 未记录 | 未记录 | 0.077798718 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 14001–15000 | 1000 | 0.0063689137 | 未记录 | 未记录 | 0.077413832 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 15001–16000 | 1000 | 0.0065832116 | 未记录 | 未记录 | 0.077749139 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 16001–17000 | 1000 | 0.0063926365 | 未记录 | 未记录 | 0.078086792 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 17001–18000 | 1000 | 0.0062111818 | 未记录 | 未记录 | 0.075840716 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 18001–19000 | 1000 | 0.0061990645 | 未记录 | 未记录 | 0.078443991 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 19001–20000 | 1000 | 0.0062560238 | 未记录 | 未记录 | 0.078155907 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| 0 | 20000 | 0.0067718632 |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| decisions_per_second_end_to_end | 20000 | 0 | 43.370232 | 2.8309409 | 51.755843 |
| gradient_norm | 20000 | 0 | 0.080085942 | 0.017892089 | 1.2521887 |
| loss | 20000 | 0 | 0.0067718632 | 0.00017961173 | 0.030764407 |
| peak_allocated_gib | 20000 | 0 | 33.134677 | 25.900713 | 33.135681 |
| seconds | 20000 | 0 | 2.9550444 | 0.70647889 | 6.6455755 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 20000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000 |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）

### evaluation/V_1/baseline_ex1/task0_eval01/results.json

| 字段 | 值 |
| --- | --- |
| checkpoint | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-002000 |
| 状态 | complete |
| 完成/计划 | [10, 10] |
| 成功/有效 | [0, 10] |
| Q Score | 0 |
| Task Progress | 23.333333 |
| 实际评估配置 | {"mode": "single2", "preset": "official-eval", "model_name": "groot", "naming_schema": "groot-runs-v2", "evaluation_id": "task0_eval01", "policy_identity": {"version": "V_1", "method": "baseline", "training_id": "V_1_baseline_task0_34_40_train02", "train_number": 2, "checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-002000", "checkpoint_step": "step-002000", "source_dir": "/nvme3/projects/memory_vla/deployments/V_1_baseline_task0_34_40_train02", "source_digest": "a8e963f4fce5120001d78d82173b687c3a05b670147fd61fce07b1e82c53ad0e", "training_seed": 42, "policy_seed": "42", "task_id": "0_34_40", "pid": 2350985, "start_ticks": 1274376450, "host": "172.28.62.17", "port": 5557, "naming_schema": "groot-runs-v2", "binding": "observed_process"}, "method": "baseline", "version": "V_1", "group": "baseline_ex1", "protocol": {"id": "b1k-groot-v1", "sha256": "620ecd00b89129120d3a8c9ffdaa4c7c44aa560991a9da3190e29b0bee940508"}, "run_tag": null, "task_id": 0, "n_envs_per_gpu": 2, "instances": {"1": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}, "base_seed": 0, "seed_source": "0", "seed_mode": "sequence", "episodes_per_gpu": 10, "synchronized_start": false, "policy_server": "172.28.62.17:5557", "action_chunk": 8, "record_video": true, "video_steps_per_render": 24, "video_fps": 20, "video_speedup": 16.0, "viewer_enabled": true, "runner_max_episode_steps": 999999999, "diagnostics": false, "wait_for_gpu": false, "gpu_wait_interval": 30.0, "appdata": {"1": "/nvme3/tmp/memory_vla/groot_runtime_gpu1/appdata"}, "invocation": ["evaluation/scripts/run_groot_eval.sh", "--gpu-index", "1", "--group", "baseline_ex1", "--mode", "single2", "--model-name", "groot", "--policy-host", "172.28.62.17", "--policy-port", "5557", "--preset", "official-eval", "--seed", "0", "--seed-mode", "sequence", "--task", "0", "--version", "V_1", "--video-steps-per-render", "24", "--record-video", "--policy-identity", "{\"version\": \"V_1\", \"method\": \"baseline\", \"training_id\": \"V_1_baseline_task0_34_40_train02\", \"train_number\": 2, \"checkpoint\": \"/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-002000\", \"checkpoint_step\": \"step-002000\", \"source_dir\": \"/nvme3/projects/memory_vla/deployments/V_1_baseline_task0_34_40_train02\", \"source_digest\": \"a8e963f4fce5120001d78d82173b687c3a05b670147fd61fce07b1e82c53ad0e\", \"training_seed\": 42, \"policy_seed\": \"42\", \"task_id\": \"0_34_40\", \"pid\": 2350985, \"start_ticks\": 1274376450, \"host\": \"172.28.62.17\", \"port\": 5557, \"naming_schema\": \"groot-runs-v2\", \"binding\": \"observed_process\"}"]} |

| 回合 | instance | seed | 成功 | Q Score | Task Progress | 终止 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 5 | 1 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 2 | 0 | 0 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 3 | 1 | 1 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 4 | 6 | 2 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 5 | 2 | 2 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 6 | 7 | 3 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 7 | 3 | 3 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 8 | 8 | 4 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 9 | 9 | 5 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 10 | 4 | 4 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |

### evaluation/V_1/baseline_ex1/task0_eval02/results.json

| 字段 | 值 |
| --- | --- |
| checkpoint | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000 |
| 状态 | complete |
| 完成/计划 | [10, 10] |
| 成功/有效 | [0, 10] |
| Q Score | 0 |
| Task Progress | 23.333333 |
| 实际评估配置 | {"mode": "single2", "preset": "official-eval", "model_name": "groot", "device": "local", "naming_schema": "groot-runs-v2", "evaluation_id": "task0_eval02", "policy_identity": {"version": "V_1", "method": "baseline", "training_id": "V_1_baseline_task0_34_40_train02", "train_number": 2, "checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000", "checkpoint_step": "step-020000", "source_dir": "/nvme3/projects/memory_vla/deployments/V_1_baseline_task0_34_40_train02", "source_digest": "a8e963f4fce5120001d78d82173b687c3a05b670147fd61fce07b1e82c53ad0e", "training_seed": 42, "policy_seed": "42", "task_id": "0_34_40", "pid": 117072, "start_ticks": 1287700566, "host": "172.28.62.17", "port": 5557, "naming_schema": "groot-runs-v2", "binding": "observed_process"}, "method": "baseline", "version": "V_1", "group": "baseline_ex1", "protocol": {"id": "b1k-groot-v1", "sha256": "620ecd00b89129120d3a8c9ffdaa4c7c44aa560991a9da3190e29b0bee940508"}, "run_tag": null, "task_id": 0, "n_envs_per_gpu": 2, "instances": {"1": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}, "base_seed": 0, "seed_source": "0", "seed_mode": "sequence", "episodes_per_gpu": 10, "synchronized_start": false, "policy_server": "172.28.62.17:5557", "action_chunk": 8, "record_video": true, "video_steps_per_render": 24, "video_fps": 20, "video_speedup": 16.0, "viewer_enabled": true, "runner_max_episode_steps": 999999999, "diagnostics": false, "wait_for_gpu": false, "gpu_wait_interval": 30.0, "appdata": {"1": "/nvme3/tmp/memory_vla/groot_runtime_gpu1/appdata"}, "invocation": ["evaluation/scripts/run_groot_eval.sh", "--gpu-index", "1", "--group", "baseline_ex1", "--mode", "single2", "--model-name", "groot", "--policy-host", "172.28.62.17", "--policy-port", "5557", "--preset", "official-eval", "--seed", "0", "--seed-mode", "sequence", "--task", "0", "--version", "V_1", "--video-steps-per-render", "24", "--record-video", "--policy-identity", "{\"version\": \"V_1\", \"method\": \"baseline\", \"training_id\": \"V_1_baseline_task0_34_40_train02\", \"train_number\": 2, \"checkpoint\": \"/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000\", \"checkpoint_step\": \"step-020000\", \"source_dir\": \"/nvme3/projects/memory_vla/deployments/V_1_baseline_task0_34_40_train02\", \"source_digest\": \"a8e963f4fce5120001d78d82173b687c3a05b670147fd61fce07b1e82c53ad0e\", \"training_seed\": 42, \"policy_seed\": \"42\", \"task_id\": \"0_34_40\", \"pid\": 117072, \"start_ticks\": 1287700566, \"host\": \"172.28.62.17\", \"port\": 5557, \"naming_schema\": \"groot-runs-v2\", \"binding\": \"observed_process\"}"]} |

| 回合 | instance | seed | 成功 | Q Score | Task Progress | 终止 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 2 | 5 | 1 | False | 0 | 66.666667 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 3 | 1 | 1 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 4 | 6 | 2 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 5 | 2 | 2 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 6 | 7 | 3 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 7 | 8 | 4 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 8 | 3 | 3 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 9 | 4 | 4 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 10 | 9 | 5 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |

### evaluation/V_1/baseline_ex1/task0_eval03/results.json

| 字段 | 值 |
| --- | --- |
| checkpoint | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000 |
| 状态 | complete |
| 完成/计划 | [10, 10] |
| 成功/有效 | [0, 10] |
| Q Score | 0 |
| Task Progress | 43.333333 |
| 实际评估配置 | {"mode": "single2", "preset": "official-eval", "model_name": "groot", "device": "local", "naming_schema": "groot-runs-v2", "evaluation_id": "task0_eval03", "policy_identity": {"version": "V_1", "method": "baseline", "training_id": "V_1_baseline_task0_34_40_train02", "train_number": 2, "checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000", "checkpoint_step": "step-020000", "source_dir": "/nvme3/projects/memory_vla/deployments/V_1_baseline_task0_34_40_train02", "source_digest": "a8e963f4fce5120001d78d82173b687c3a05b670147fd61fce07b1e82c53ad0e", "training_seed": 42, "policy_seed": "42", "task_id": "0_34_40", "pid": 117072, "start_ticks": 1287700566, "host": "172.28.62.17", "port": 5557, "naming_schema": "groot-runs-v2", "binding": "observed_process"}, "method": "baseline", "version": "V_1", "group": "baseline_ex1", "protocol": {"id": "b1k-groot-v1", "sha256": "620ecd00b89129120d3a8c9ffdaa4c7c44aa560991a9da3190e29b0bee940508"}, "run_tag": null, "task_id": 0, "n_envs_per_gpu": 2, "instances": {"0": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}, "base_seed": 0, "seed_source": "0", "seed_mode": "sequence", "episodes_per_gpu": 10, "synchronized_start": false, "policy_server": "172.28.62.17:5557", "action_chunk": 8, "record_video": true, "video_steps_per_render": 24, "video_fps": 20, "video_speedup": 16.0, "viewer_enabled": true, "runner_max_episode_steps": 999999999, "diagnostics": false, "wait_for_gpu": false, "gpu_wait_interval": 30.0, "appdata": {"0": "/nvme3/tmp/memory_vla/groot_runtime_gpu0/appdata"}, "invocation": ["evaluation/scripts/run_groot_eval.sh", "--gpu-index", "0", "--group", "baseline_ex1", "--mode", "single2", "--model-name", "groot", "--policy-host", "172.28.62.17", "--policy-port", "5557", "--preset", "official-eval", "--seed", "0", "--seed-mode", "sequence", "--task", "0", "--version", "V_1", "--video-steps-per-render", "24", "--record-video", "--policy-identity", "{\"version\": \"V_1\", \"method\": \"baseline\", \"training_id\": \"V_1_baseline_task0_34_40_train02\", \"train_number\": 2, \"checkpoint\": \"/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000\", \"checkpoint_step\": \"step-020000\", \"source_dir\": \"/nvme3/projects/memory_vla/deployments/V_1_baseline_task0_34_40_train02\", \"source_digest\": \"a8e963f4fce5120001d78d82173b687c3a05b670147fd61fce07b1e82c53ad0e\", \"training_seed\": 42, \"policy_seed\": \"42\", \"task_id\": \"0_34_40\", \"pid\": 117072, \"start_ticks\": 1287700566, \"host\": \"172.28.62.17\", \"port\": 5557, \"naming_schema\": \"groot-runs-v2\", \"binding\": \"observed_process\"}"]} |

| 回合 | instance | seed | 成功 | Q Score | Task Progress | 终止 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 2 | 5 | 1 | False | 0 | 66.666667 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 3 | 1 | 1 | False | 0 | 66.666667 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 4 | 6 | 2 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 5 | 7 | 3 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 6 | 2 | 2 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 7 | 3 | 3 | False | 0 | 66.666667 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 8 | 8 | 4 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 9 | 9 | 5 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 10 | 4 | 4 | False | 0 | 66.666667 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |


## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_baseline_task0_34_40_train02/baseline/events/b6c7f586d8a75220400d-55f9a564b2be/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_baseline_task0_34_40_train02/baseline/events/b6c7f586d8a75220400d-55f9a564b2be/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/baseline_torchrun.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_baseline_task0_34_40_train02/baseline/events/b6c7f586d8a75220400d-55f9a564b2be/recorded/logs/baseline_torchrun.log)
- [recorded/logs/controller.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_baseline_task0_34_40_train02/baseline/events/b6c7f586d8a75220400d-55f9a564b2be/recorded/logs/controller.log)
- [recorded/logs/policy_V_1_baseline_task0_34_40_train02_step-002000_port5557.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_baseline_task0_34_40_train02/baseline/events/b6c7f586d8a75220400d-55f9a564b2be/recorded/logs/policy_V_1_baseline_task0_34_40_train02_step-002000_port5557.log)
- [recorded/logs/policy_V_1_baseline_task0_34_40_train02_step-020000_port5557.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_baseline_task0_34_40_train02/baseline/events/b6c7f586d8a75220400d-55f9a564b2be/recorded/logs/policy_V_1_baseline_task0_34_40_train02_step-020000_port5557.log)
