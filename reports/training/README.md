# 训练与评估自动汇总

由 `scripts/training_archive.py` 按固定规则生成，无 LLM 参与。原始数据及 SHA-256 清单见各事件链接。

首次安装只补录指定历史 run；随后自动记录工作台新训练及已有训练的完成、暂停、失败、取消事件。
训练显示最近一次归档终态；训练恢复后，等下一个终态再更新。评估独立收录完成、中断、失败和取消的结果，不要求训练已归档。运行中的评估不计作终态。

Loss 为训练记录中的 loss；V2.1 为 fm + 配方 state_weight × state；N1.7 分组 flow MSE 与 Trainer 日志区间 Loss 分列。首尾均值各取最多100条记录，保留重复 step 并报告数量；缺失/非有限值不当作零。epoch 均值不代表完整 epoch。

| 设备 / run / arm | 归档状态 | optimizer step / 当前停止目标 | 首100 Loss | 末100 Loss | 原始记录数 |
| --- | --- | --- | --- | --- | --- |
| [a100/b1k2026__v0__v00__train001/baseline](runs/a100/b1k2026__v0__v00__train001/baseline/training_report.md) | complete | 6000 / 6000 | 未记录 | 未记录 | 6000 |
| [a100/b1k2026__v0__v00__train002/baseline](runs/a100/b1k2026__v0__v00__train002/baseline/training_report.md) | complete | 6000 / 6000 | 未记录 | 未记录 | 6000 |
| [a100/b1k2026__v0__v00__train003/baseline](runs/a100/b1k2026__v0__v00__train003/baseline/training_report.md) | failed | 2000 / 6000 | 未记录 | 未记录 | 2000 |
| [a100/b1k2026__v0__v00__train004/baseline](runs/a100/b1k2026__v0__v00__train004/baseline/training_report.md) | paused | 356 / 6000 | 1.0706615 | 0.7058932 | 356 |
| [a100/v1__test01__exp13__run001/memory_v1](runs/a100/v1__test01__exp13__run001/memory_v1/training_report.md) | completed | 16000 / 16000 | 0.018298337 | 0.010263368 | 16000 |
| [a100/v2.1__test01__exp14__run001/baseline](runs/a100/v2.1__test01__exp14__run001/baseline/training_report.md) | completed | 6000 / 6000 | 0.080086173 | 0.014469525 | 6000 |
| [a100/v2_1__test02__exp01__run001/baseline](runs/a100/v2_1__test02__exp01__run001/baseline/training_report.md) | completed | 3000 / 3000 | 0.014303987 | 0.011696154 | 3000 |
| [a100/v2_1__test02__exp01__run003/baseline](runs/a100/v2_1__test02__exp01__run003/baseline/training_report.md) | paused | 5000 / 6000 | 0.037762 | 0.016921 | 500 |
| [a100/v2_1__test02__exp01__run003__preflight001/baseline](runs/a100/v2_1__test02__exp01__run003__preflight001/baseline/training_report.md) | completed | 4 / 4 | 未记录 | 未记录 | 4 |

## 闭环评估总表

覆盖本机 `evaluation/V_*/` 下的终态结果，包括历史训练和身份未完整记录的评估。未记录字段保留为空缺，不推断归属。中断作业的已完成回合与计划回合分别列出。

| 评估 / 原始数据 | 训练 run | checkpoint | 结果状态 / 工作台状态 | job ID | 完成 / 计划回合 | 成功 / 有效回合 | 平均任务进度（原值） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [evaluation/V_1/memory/a6000_task40_eval10/results.json](evaluations/0195dd7c8deb64e9/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-004000 | complete / complete | 9181724ab74d | 10 / 10 | 0 / 10 | 42.5 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval03/results.json](evaluations/04a5d0a90ede32a6/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_1/memory/a6000_task40_eval07/results.json](evaluations/09401d5ed6c328e8/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-003000 | complete / complete | 85cd4a2ab188 | 10 / 10 | 0 / 10 | 38.75 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval06/results.json](evaluations/0a74a14d6f11b340/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_1/memory/a6000_task40_eval08/results.json](evaluations/0b127bf909578176/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-003000 | complete / complete | e6cb8bdcf7c7 | 10 / 10 | 0 / 10 | 40 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval01/results.json](evaluations/0ee72f62fbbb8406/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_1/baseline/groot_task21_1/results.json](evaluations/1011d2a5f9c73a71/results.json) | 未记录 | 未记录 | interrupted / 未记录 | 未记录 | 4 / 10 | 0 / 4 | 17.857143 |
| [evaluation/V_1/official/task40_eval01/results.json](evaluations/17440125718730e3/results.json) | 未记录 | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k | complete / complete | ef1df88156ef | 10 / 10 | 0 / 10 | 37.5 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval04/results.json](evaluations/23a246d9a3a01a1a/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_1/memory/a6000_task40_eval05/results.json](evaluations/2514585a5d70e5e3/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-002000 | complete / complete | 63763ccbfb97 | 10 / 10 | 0 / 10 | 38.75 |
| [evaluation/V_1/baseline/groot_task0_1/results.json](evaluations/298ec0633169c701/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 30 |
| [evaluation/V_1/official_initial/task0_eval01/results.json](evaluations/2daccb760177db6f/results.json) | 未记录 | /nvme3/projects/memory_vla/checkpoints/groot_n1d6_behavior1k | complete / 未记录 | 未记录 | 1 / 1 | 0 / 1 | 66.666667 |
| [evaluation/V_1/ablation_eps12/task40_eval01/results.json](evaluations/316635f3b98c1758/results.json) | V_1_ablation_eps12_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_ablation_eps12_task40_train01/memory_v1/checkpoints/step-004000 | complete / 未记录 | 未记录 | 10 / 10 | 1 / 10 | 35 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval02/results.json](evaluations/3f4c7392fde70509/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_0/baseline/groot_task0_1/results.json](evaluations/411c6b8aa24d66ea/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 36.666667 |
| [evaluation/V_1/memory/a6000_task40_eval06/results.json](evaluations/4eb68454ba149939/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-002000 | complete / complete | c52e726ca9ba | 10 / 10 | 0 / 10 | 42.5 |
| [evaluation/V_1/ablation_eps12/a6000_task40_eval01/results.json](evaluations/51c0aaf448c20a69/results.json) | V_1_ablation_eps12_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_ablation_eps12_task40_train01/memory_v1/checkpoints/step-000300 | complete / complete | 90d4f9da50ba | 10 / 10 | 0 / 10 | 47.5 |
| [evaluation/V_1/official/a6000_task40_eval01/results.json](evaluations/537fde5b6d9917ec/results.json) | 未记录 | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k | complete / complete | 1b34709de3b4 | 10 / 10 | 0 / 10 | 45 |
| [evaluation/V_1/memory_ex1/task34_eval01/results.json](evaluations/621b5f083bdac418/results.json) | V_1_memory_task0_34_40_train02 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000 | complete / complete | c854e29ff9ea | 10 / 10 | 0 / 10 | 7.5 |
| [evaluation/V_1/ablation_eps12/a6000_task40_eval03/results.json](evaluations/63a7eab26b811c19/results.json) | V_1_ablation_eps12_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_ablation_eps12_task40_train01/memory_v1/checkpoints/step-004000 | complete / complete | 763498995512 | 10 / 10 | 0 / 10 | 42.5 |
| [evaluation/V_1/experment_1/groot_task21_1/results.json](evaluations/65c4d17e9c835d81/results.json) | 未记录 | 未记录 | interrupted / 未记录 | 未记录 | 4 / 10 | 0 / 4 | 17.857143 |
| [evaluation/V_2_1/baseline/task40_eval01/results.json](evaluations/66f7c59167f59258/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | cancelled / cancelled | a307b9229a19 | 10 / 50 | 0 / 10 | 45 |
| [evaluation/V_1/memory/task34_eval02/results.json](evaluations/67df7e16ee2314f7/results.json) | V_1_mem_task34 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_mem_task34/memory_v1/checkpoints/step-003000 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 25 |
| [evaluation/V_1/memory/a6000_task40_eval04/results.json](evaluations/681db8d33b7ef5e8/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-002000 | complete / complete | 93b7c341ee3c | 10 / 10 | 0 / 10 | 47.5 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval05/results.json](evaluations/6b4a3eab8a9a0b02/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_1/memory/task40_eval14/results.json](evaluations/6bcd6e21f4b9fdc5/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-004000 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 46.25 |
| [evaluation/V_1/memory/a6000_task40_eval03/results.json](evaluations/6f7640c6eceac805/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-001000 | complete / complete | a78f45d6088d | 10 / 10 | 0 / 10 | 42.5 |
| [evaluation/V_1/memory/task40_eval15/results.json](evaluations/85718b166932cb57/results.json) | v1__test01__exp13__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/memory_v1/checkpoints/v1__test01__exp13__run001__step016000 | complete / complete | 6f32f5b13ab3 | 10 / 10 | 0 / 10 | 22.5 |
| [evaluation/V_1/baseline/task34_eval01/results.json](evaluations/8cdc10c0698fa8be/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 20 |
| [evaluation/V_1/official/task40_eval02/results.json](evaluations/9796e273fe322fe7/results.json) | 未记录 | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k | complete / complete | f7880843345d | 10 / 10 | 0 / 10 | 42.5 |
| [evaluation/V_1/memory_office/task40_eval01/results.json](evaluations/9fea9047a06e778a/results.json) | v1__test01__exp12__run005 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step006000 | complete / complete | b5e45aa5f040 | 10 / 10 | 0 / 10 | 32.5 |
| [evaluation/V_1/baseline_ex1/task0_eval01/results.json](evaluations/adacd159015ff796/results.json) | V_1_baseline_task0_34_40_train02 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-002000 | complete / complete | 2760c8694fc4 | 10 / 10 | 0 / 10 | 23.333333 |
| [evaluation/V_1/memory/task40_eval13/results.json](evaluations/afe93758993e2bfa/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-004000 | complete / complete | 5ac05b9e1822 | 10 / 10 | 0 / 10 | 50 |
| [evaluation/V_1/official/task40_eval03/results.json](evaluations/b776e8d1d7be765c/results.json) | 未记录 | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k | complete / complete | 376356328af7 | 10 / 10 | 0 / 10 | 35 |
| [evaluation/V_1/memory/a6000_task40_eval01/results.json](evaluations/b89a3a1f1ddba136/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-000300 | complete / complete | 63fa59aa7814 | 10 / 10 | 0 / 10 | 38.75 |
| [evaluation/V_2_1/baseline/task40_eval02/results.json](evaluations/bbed224e80001c9a/results.json) | v2_1__test02__exp01__run003 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003/run/checkpoints/v2_1__test02__exp01__run003__step005000 | complete / complete | fd6adbb87f7d | 10 / 10 | 0 / 10 | 22.5 |
| [evaluation/V_0/baseline/groot_task21_1/results.json](evaluations/c4b95b34d4853c46/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 34.761905 |
| [evaluation/V_1/memory_ex1/task0_eval01/results.json](evaluations/c84432c641387f00/results.json) | V_1_memory_task0_34_40_train02 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 30 |
| [evaluation/V_1/memory/a6000_task40_eval09/results.json](evaluations/ca164cec7c589794/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-003000 | complete / complete | 15d25a20d819 | 10 / 10 | 0 / 10 | 46.25 |
| [evaluation/V_1/baseline_ex1/task0_eval02/results.json](evaluations/cec3f39b9508a8d8/results.json) | V_1_baseline_task0_34_40_train02 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 23.333333 |
| [evaluation/V_1/memory/a6000_task40_eval02/results.json](evaluations/d9ac5b9d4db6a196/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-000300 | complete / complete | f7865372ab0e | 10 / 10 | 0 / 10 | 45 |
| [evaluation/V_1/official/task0_eval01/results.json](evaluations/e20b7cfc9895b3f0/results.json) | official_baseline_task0_34_40_1000 | /nvme3/projects/memory_vla/outputs/official_baseline_task0_34_40_1000/checkpoint-1000 | complete / 未记录 | 未记录 | 1 / 1 | 0 / 1 | 33.333333 |
| [evaluation/V_1/ablation_eps12/a6000_task40_eval02/results.json](evaluations/e2a6d9615a50dce5/results.json) | V_1_ablation_eps12_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_ablation_eps12_task40_train01/memory_v1/checkpoints/step-002000 | complete / complete | cb52d2dbded4 | 10 / 10 | 0 / 10 | 43.75 |
| [evaluation/V_1/baseline_ex1/task0_eval03/results.json](evaluations/eadd60eed01eead0/results.json) | V_1_baseline_task0_34_40_train02 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 43.333333 |
| [evaluation/V_0/baseline/groot_task22_1/results.json](evaluations/fa1d752da59738bb/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 20.666667 |
| [evaluation/V_0/baseline/groot_task34_1/results.json](evaluations/fa77092b6350fd5b/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 30 |

## b1k2026__v0__v00__train001 / baseline / a100

证据：[清单](runs/a100/b1k2026__v0__v00__train001/baseline/events/e044c5a1e74343afc2fb-02a4d91fa52d/MANIFEST.json)、[实际配方与统计](runs/a100/b1k2026__v0__v00__train001/baseline/events/e044c5a1e74343afc2fb-02a4d91fa52d/workbench.json)、[最近终态](runs/a100/b1k2026__v0__v00__train001/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train001`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/100177e7d325e8af9fb17c89b05f6c4db1d964e9b1d528246be32d20e8addc7c`；源码 digest：`100177e7d325e8af9fb17c89b05f6c4db1d964e9b1d528246be32d20e8addc7c`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train001"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–6000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train001__preflight001 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | False |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 1 |
| global_batch_size | 16 |
| gpus | [0, 1] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0_0 / N1.7：Task40首个两A100正式基线，Batch64，6000步 |
| num_shards_per_epoch | 100000 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train001 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| supersedes_run | v0_0__test04__exp01__run002 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| training.use_ddp | True |
| tune_diffusion_model | True |
| tune_llm | False |
| tune_projector | True |
| tune_visual | False |
| version | V_0_0 |
| video_backend | torchcodec |
| warmup_ratio | 0.05 |
| weight_decay | 1e-05 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 6000 | 0 | 0 | 4.341731e+10 | 38527932928 / 43418125312 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.bias | 6000 | 0 | 0 | 0.0011012111 | 0.00022542458 / 0.0045935665 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 6000 | 0 | 0 | 0.010253643 | 0.0037103915 / 0.034656323 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_2.bias | 6000 | 0 | 0 | 0.0030228726 | 0.0006489628 / 0.012478902 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_2.weight | 6000 | 0 | 0 | 0.013988057 | 0.0040490828 / 0.051839933 |
| lr | 6000 | 1 | 0 | 5e-05 | 0 / 0.0001 |
| samples_per_second | 6000 | 0 | 0 | 45.229612 | 0.99433255 / 51.699771 |
| step_seconds | 6000 | 0 | 0 | 4.1649967 | 1.2335393 / 64.524171 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 6000 | 未记录 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train001/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train001/step004000/checkpoint |
| 2000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train001/step002000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train001__step004000 | f7518606c5f6 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train001__step002000 | 90aaff8721b3 | complete | 10 | 0 | 0 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train002 / baseline / a100

证据：[清单](runs/a100/b1k2026__v0__v00__train002/baseline/events/845f3cb72afe6cc5ddad-0c317ab0ed7d/MANIFEST.json)、[实际配方与统计](runs/a100/b1k2026__v0__v00__train002/baseline/events/845f3cb72afe6cc5ddad-0c317ab0ed7d/workbench.json)、[最近终态](runs/a100/b1k2026__v0__v00__train002/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train002`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/1d3c4bb6acd8e845fff7e40af48438a8ba56e4397d9e9e1d7e05ca218dc397b5`；源码 digest：`1d3c4bb6acd8e845fff7e40af48438a8ba56e4397d9e9e1d7e05ca218dc397b5`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train002"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–6000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train002__preflight001 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | False |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 1e-05, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 2 |
| global_batch_size | 16 |
| gpus | [0, 1, 2, 3] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 6000 |
| microbatch | 4 |
| minimum_free_mib | 44000 |
| notes | V0_0 / N1.7：Task40低学习率1e-5重训对照，四A100 Batch64，6000步 |
| num_shards_per_epoch | 100000 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train002 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| training.use_ddp | True |
| tune_diffusion_model | True |
| tune_llm | False |
| tune_projector | True |
| tune_visual | False |
| version | V_0_0 |
| video_backend | torchcodec |
| warmup_ratio | 0.05 |
| weight_decay | 1e-05 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 6000 | 0 | 0 | 4.2352796e+10 | 38527736320 / 42353433600 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.bias | 6000 | 0 | 0 | 0.0022103728 | 0.00043939421 / 0.0053434772 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 6000 | 0 | 0 | 0.021971541 | 0.0059792539 / 0.04467402 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_2.bias | 6000 | 0 | 0 | 0.0073189093 | 0.0014245819 / 0.013148348 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_2.weight | 6000 | 0 | 0 | 0.039179419 | 0.0092146732 / 0.077058084 |
| lr | 6000 | 1 | 0 | 5e-06 | 0 / 1e-05 |
| samples_per_second | 6000 | 0 | 0 | 36.690675 | 0.98286522 / 53.689111 |
| step_seconds | 6000 | 0 | 0 | 4.4100433 | 1.191776 / 65.002144 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 6000 | 未记录 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train002/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train002/step004000/checkpoint |
| 2000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train002/step002000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train002__step002000 | a3cd77aba2bb | complete | 10 | 0 | 0 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train003 / baseline / a100

证据：[清单](runs/a100/b1k2026__v0__v00__train003/baseline/events/07f1a927f3efc5c567f9-9fe417f948ac/MANIFEST.json)、[实际配方与统计](runs/a100/b1k2026__v0__v00__train003/baseline/events/07f1a927f3efc5c567f9-9fe417f948ac/workbench.json)、[最近终态](runs/a100/b1k2026__v0__v00__train003/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train003`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/0feb65bba3c8fe20dab56adbf19ab29bb1c3b25681803c947868fc6a7be86a2d`；源码 digest：`0feb65bba3c8fe20dab56adbf19ab29bb1c3b25681803c947868fc6a7be86a2d`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train003"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–2000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train003__preflight001 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | True |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| depends_on | ["b1k2026__v0__v00__train002"] |
| effective_batch | 64 |
| engineering_only | False |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 3e-05, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 3 |
| global_batch_size | 16 |
| gpus | [0, 1, 2, 3] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 3e-05 |
| max_steps | 6000 |
| microbatch | 4 |
| minimum_free_mib | 44000 |
| notes | V0_0 / N1.7：Task40学习率3e-5独立对照，四A100 Batch64，6000步 |
| num_shards_per_epoch | 100000 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train003 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| training.use_ddp | True |
| tune_diffusion_model | True |
| tune_llm | False |
| tune_projector | True |
| tune_visual | False |
| version | V_0_0 |
| video_backend | torchcodec |
| warmup_ratio | 0.05 |
| weight_decay | 1e-05 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 2000 | 0 | 0 | 4.2348497e+10 | 38527736320 / 42350408704 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.bias | 2000 | 0 | 0 | 0.0019970567 | 0.00046249593 / 0.0041632955 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 2000 | 0 | 0 | 0.018464969 | 0.0071212081 / 0.046854418 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_2.bias | 2000 | 0 | 0 | 0.0065815234 | 0.0014421562 / 0.011111205 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_2.weight | 2000 | 0 | 0 | 0.032053296 | 0.010176715 / 0.079247057 |
| lr | 2000 | 0 | 0 | 2.5970619e-05 | 1e-07 / 3e-05 |
| samples_per_second | 2000 | 0 | 0 | 48.289379 | 0.92227973 / 54.262487 |
| step_seconds | 2000 | 0 | 0 | 4.006755 | 1.1801023 / 69.693668 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 2000 | 未记录 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 2000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train003/step002000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train004 / baseline / a100

证据：[清单](runs/a100/b1k2026__v0__v00__train004/baseline/events/d17a31fba5741d9dcc6e-ae23fb42b6d3/MANIFEST.json)、[实际配方与统计](runs/a100/b1k2026__v0__v00__train004/baseline/events/d17a31fba5741d9dcc6e-ae23fb42b6d3/workbench.json)、[最近终态](runs/a100/b1k2026__v0__v00__train004/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/16de64c92dd813816f033a1654b5200c4b8d85e2f6091a3fcb4b42b80fa0cdab`；源码 digest：`16de64c92dd813816f033a1654b5200c4b8d85e2f6091a3fcb4b42b80fa0cdab`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train004"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–356；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train004__preflight001 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | True |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| depends_on | ["b1k2026__v0__v00__train002"] |
| effective_batch | 64 |
| engineering_only | False |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 1e-05, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 4 |
| global_batch_size | 16 |
| gpus | [0, 1, 2, 3] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 6000 |
| microbatch | 4 |
| minimum_free_mib | 44000 |
| notes | V0_0 / N1.7：Task40 LR1e-5固定学习率对照，仅改变Cosine调度 |
| num_shards_per_epoch | 100000 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train004 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "constant_with_warmup", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
| training.bf16 | True |
| training.eval_strategy | no |
| training.fp16 | False |
| training.logging_steps | 10 |
| training.lr_scheduler_type | constant_with_warmup |
| training.max_grad_norm | 1 |
| training.optim | adamw_torch_fused |
| training.save_only_model | False |
| training.save_total_limit | 5 |
| training.tf32 | True |
| training.use_ddp | True |
| tune_diffusion_model | True |
| tune_llm | False |
| tune_projector | True |
| tune_visual | False |
| version | V_0_0 |
| video_backend | torchcodec |
| warmup_ratio | 0.05 |
| weight_decay | 1e-05 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 356 | 0 | 0 | 4.2339671e+10 | 38527738368 / 42350410752 |
| flow_loss.base | 356 | 0 | 0 | 1.083297 | 0.80371652 / 1.3603634 |
| flow_loss.left_arm | 356 | 0 | 0 | 0.88384398 | 0.40668157 / 1.1217572 |
| flow_loss.left_gripper | 356 | 0 | 0 | 0.91504475 | 0.52491072 / 1.1851824 |
| flow_loss.right_arm | 356 | 0 | 0 | 0.89495893 | 0.45418102 / 1.0992135 |
| flow_loss.right_gripper | 356 | 0 | 0 | 1.284727 | 0.52508061 / 2.286532 |
| flow_loss.torso | 356 | 0 | 0 | 0.94696872 | 0.58655125 / 1.1695227 |
| flow_loss.total | 356 | 0 | 0 | 0.94300687 | 0.5303488 / 1.1422791 |
| global_gradient_norm | 356 | 0 | 0 | 0.75445294 | 0.15684293 / 2.4200504 |
| gradient_norms.action_head.action_decoder.layer1.W | 356 | 0 | 0 | 0.19992913 | 0.073539481 / 0.37274402 |
| gradient_norms.action_head.action_encoder.W1.W | 356 | 0 | 0 | 0.038479959 | 0.0016207262 / 0.11218001 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 356 | 0 | 0 | 0.013776516 | 0.0060706912 / 0.032430511 |
| gradient_norms.action_head.position_embedding.weight | 356 | 0 | 0 | 0.016702672 | 0.00056468969 / 0.05882578 |
| gradient_norms.action_head.state_encoder.layer1.W | 356 | 0 | 0 | 0.0033766367 | 6.2670704e-05 / 0.014677166 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 356 | 0 | 0 | 0.0014646249 | 6.1985193e-05 / 0.0063212747 |
| gradient_norms.action_head.vlln.weight | 356 | 0 | 0 | 0.0028030747 | 0.00022375101 / 0.0077270339 |
| lr | 356 | 0 | 0 | 5.8005618e-06 | 3.3333333e-08 / 1e-05 |
| lr_used | 356 | 1 | 0 | 5.7724719e-06 | 0 / 1e-05 |
| samples_per_second | 356 | 0 | 0 | 32.349545 | 0.89535789 / 37.102612 |
| step_seconds | 356 | 0 | 0 | 4.2313093 | 1.7344999 / 71.335692 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 356 | 0.94300687 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 356 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004/step000356/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## v1__test01__exp13__run001 / memory_v1 / a100

证据：[清单](runs/a100/v1__test01__exp13__run001/memory_v1/events/204b3706c90523df31cb-958f37778991/MANIFEST.json)、[实际配方与统计](runs/a100/v1__test01__exp13__run001/memory_v1/events/204b3706c90523df31cb-958f37778991/workbench.json)、[最近终态](runs/a100/v1__test01__exp13__run001/memory_v1/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001`；源码：`/nvme3/projects/memory_vla/deployments/v1__test01__exp13__run001__resume002`；源码 digest：`68b6d82b8ed2608046b86ab39c58442d22f122f5e46fc4e62c2dafc05324fc85`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": "test01", "experiment_id": "exp13", "training_id": "v1__test01__exp13__run001", "run": "v1__test01__exp13__run001"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B", "label": "官方 GR00T N1.6-3B · 通用预训练", "mode": "resume", "optimizer_restored": true, "resume_checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/memory_v1/checkpoints/v1__test01__exp13__run001__step011000", "resume_record": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/config/web_resume_latest.json", "resume_step": 11000, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/memory_v1/config/ddp.json"}

原始指标：已归档；step 范围 1–16000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 16000；原始配置 steps 20000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/memory_v1/config/ddp.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/config/web_resume_latest.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B |
| checkpoint_interval | 1000 |
| dataloader_workers | 4 |
| dataset | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/dataset |
| disable_early_stopping | True |
| fine_tuning_mode | full |
| freeze_action_dit | False |
| freeze_action_projector | False |
| freeze_action_vlln | False |
| freeze_llm | False |
| freeze_memory | False |
| freeze_vision | False |
| freeze_vision_projector | False |
| frozen_eagle | False |
| fsdp_accumulation | retain |
| global_decisions_max | 256 |
| global_windows_per_step | 16 |
| gpus | 0,1,2,3 |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | False |
| history_sampling | random_ordered |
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
| memory_update_fused | False |
| microbatch | 8 |
| optimizer_eps | 1e-08 |
| original_steps | 20000 |
| scheduler | constant |
| seed | 42 |
| sharding | SHARD_GRAD_OP |
| steps | 20000 |
| stop_after_step | 16000 |
| tasks | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49] |
| train_episodes | 10000 |
| training_protocol | memoryvla_openvla_b1k_group16_raw_v2 |
| validation_enabled | False |
| validation_episodes | 0 |
| validation_gpu | 未记录 |
| validation_interval | 500 |
| warmup_steps | 0 |
| weight_decay | 0 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| body_flow_mse.base | 16000 | 0 | 0 | 0.046135908 | 0.021346877 / 0.10330422 |
| body_flow_mse.left_arm | 16000 | 0 | 0 | 0.0037072393 | 0.0010008509 / 0.0088993186 |
| body_flow_mse.left_gripper | 16000 | 0 | 0 | 0.014358659 | 0.0004159218 / 0.12042696 |
| body_flow_mse.right_arm | 16000 | 0 | 0 | 0.0037613074 | 0.0013743278 / 0.011758543 |
| body_flow_mse.right_gripper | 16000 | 0 | 0 | 0.021151277 | 0.00058703236 / 0.48197294 |
| body_flow_mse.torso | 16000 | 0 | 0 | 0.010984494 | 0.0032411045 / 0.041966953 |
| component_grad_norms.action_head.memory_ | 1606 | 0 | 14394 | 0.014034947 | 0.0063512973 / 0.67722178 |
| component_grad_norms.action_head.model | 1606 | 0 | 14394 | 0.017741879 | 0.010104267 / 0.33657992 |
| component_grad_norms.backbone | 1606 | 0 | 14394 | 0.035884107 | 0.012273719 / 0.84627712 |
| component_grad_norms.memory.cognitive | 1606 | 0 | 14394 | 0.0003467866 | 1.7388116e-05 / 0.24329323 |
| component_grad_norms.memory.perceptual | 1606 | 0 | 14394 | 0.017951811 | 0.0074211969 / 1.3431749 |
| decisions_per_second_end_to_end | 16000 | 0 | 0 | 27.396739 | 3.6985744 / 42.087169 |
| gradient_norm | 16000 | 0 | 0 | 0.09729311 | 0.040563975 / 3.5800807 |
| gradient_norm_after_clip | 16000 | 0 | 0 | 0.096931286 | 0.040563975 / 1 |
| learning_rate | 1606 | 0 | 14394 | 2e-05 | 2e-05 / 2e-05 |
| loss | 16000 | 0 | 0 | 0.01174502 | 0.0068790678 / 0.047464521 |
| memory_gradients.cognitive.gate_fusion_blocks.proj.bias | 1606 | 0 | 14394 | 1.7397563e-06 | 7.1420295e-08 / 0.0011871384 |
| memory_gradients.cognitive.gate_fusion_blocks.proj.weight | 1606 | 0 | 14394 | 0.00033285409 | 1.4074207e-05 / 0.23634218 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.k_proj.bias | 1606 | 0 | 14394 | 3.6864456e-11 | 2.714322e-12 / 1.0459651e-08 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.k_proj.weight | 1606 | 0 | 14394 | 7.7868023e-07 | 1.9706301e-08 / 0.00049827714 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.q_proj.bias | 1606 | 0 | 14394 | 5.8037601e-09 | 1.0233006e-10 / 4.2009115e-06 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.q_proj.weight | 1606 | 0 | 14394 | 7.8623734e-07 | 2.0229459e-08 / 0.00048670874 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.v_proj.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.v_proj.weight | 1606 | 0 | 14394 | 1.4006497e-05 | 1.2328613e-06 / 0.0090356907 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.k_proj.bias | 1606 | 0 | 14394 | 7.622054e-11 | 4.9073475e-12 / 1.4745387e-08 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.k_proj.weight | 1606 | 0 | 14394 | 1.5928522e-06 | 3.9980918e-08 / 0.00063324609 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.q_proj.bias | 1606 | 0 | 14394 | 3.2966749e-08 | 8.4857144e-10 / 1.4269465e-05 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.q_proj.weight | 1606 | 0 | 14394 | 1.4952272e-06 | 3.8505053e-08 / 0.00064093049 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.v_proj.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.v_proj.weight | 1606 | 0 | 14394 | 6.9641394e-05 | 7.285817e-06 / 0.043938149 |
| memory_gradients.cognitive.timestep_encoder.mlp.0.bias | 1606 | 0 | 14394 | 2.0262791e-09 | 1.3420566e-10 / 3.6676246e-07 |
| memory_gradients.cognitive.timestep_encoder.mlp.0.weight | 1606 | 0 | 14394 | 9.3684508e-08 | 6.5549348e-09 / 1.7708997e-05 |
| memory_gradients.cognitive.timestep_encoder.mlp.2.bias | 1606 | 0 | 14394 | 7.1256097e-11 | 5.0611737e-12 / 1.1522299e-08 |
| memory_gradients.cognitive.timestep_encoder.mlp.2.weight | 1606 | 0 | 14394 | 1.7901431e-07 | 1.2152374e-08 / 3.3687385e-05 |
| memory_gradients.perceptual.gate_fusion_blocks.proj.bias | 1606 | 0 | 14394 | 8.4269593e-05 | 3.4438155e-05 / 0.0044070305 |
| memory_gradients.perceptual.gate_fusion_blocks.proj.weight | 1606 | 0 | 14394 | 0.0011684852 | 0.00048447389 / 0.06698411 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.k_proj.bias | 1606 | 0 | 14394 | 8.4015769e-10 | 3.6489448e-10 / 2.839379e-09 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.k_proj.weight | 1606 | 0 | 14394 | 1.1325131e-05 | 2.7485894e-06 / 5.2741267e-05 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.q_proj.bias | 1606 | 0 | 14394 | 3.0525966e-06 | 1.0629018e-06 / 1.5850614e-05 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.q_proj.weight | 1606 | 0 | 14394 | 9.1517242e-06 | 2.53027e-06 / 3.9186016e-05 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.v_proj.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.v_proj.weight | 1606 | 0 | 14394 | 0.0019870114 | 0.00068950176 / 0.13236961 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.weight | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.k_proj.bias | 1606 | 0 | 14394 | 7.0086136e-10 | 3.5371758e-10 / 2.2241702e-09 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.k_proj.weight | 1606 | 0 | 14394 | 8.7264068e-06 | 2.8936729e-06 / 4.5961518e-05 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.q_proj.bias | 1606 | 0 | 14394 | 5.7657702e-07 | 2.0670041e-07 / 2.9165601e-06 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.q_proj.weight | 1606 | 0 | 14394 | 8.4309272e-06 | 2.8889215e-06 / 5.148265e-05 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.v_proj.bias | 0 | 0 | 16000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.v_proj.weight | 1606 | 0 | 14394 | 0.00044701956 | 0.00019617287 / 0.025733588 |
| memory_gradients.perceptual.timestep_encoder.mlp.0.bias | 1606 | 0 | 14394 | 2.6030578e-07 | 3.545679e-08 / 3.2059384e-06 |
| memory_gradients.perceptual.timestep_encoder.mlp.0.weight | 1606 | 0 | 14394 | 4.2747538e-06 | 5.8721071e-07 / 4.6182191e-05 |
| memory_gradients.perceptual.timestep_encoder.mlp.2.bias | 1606 | 0 | 14394 | 3.1333851e-09 | 8.7195651e-10 / 2.4014629e-08 |
| memory_gradients.perceptual.timestep_encoder.mlp.2.weight | 1606 | 0 | 14394 | 4.9924942e-06 | 1.0510596e-06 / 4.6857498e-05 |
| memory_gradients.perceptual_encoder.excite.1.bias | 1606 | 0 | 14394 | 4.2625449e-05 | 1.4993604e-05 / 0.0023295539 |
| memory_gradients.perceptual_encoder.excite.1.weight | 1606 | 0 | 14394 | 0.00045077873 | 0.00020290818 / 0.027345436 |
| memory_gradients.perceptual_encoder.excite.3.bias | 1606 | 0 | 14394 | 0.00010810408 | 4.9648363e-05 / 0.0055278721 |
| memory_gradients.perceptual_encoder.excite.3.weight | 1606 | 0 | 14394 | 0.00012683639 | 6.3153864e-05 / 0.0080939578 |
| memory_gradients.perceptual_encoder.expand.weight | 1606 | 0 | 14394 | 0.0085097273 | 0.0038583309 / 0.43769652 |
| memory_gradients.perceptual_encoder.reduce.weight | 1606 | 0 | 14394 | 0.015144082 | 0.0059901718 / 1.2436821 |
| peak_allocated_gib | 16000 | 0 | 0 | 37.315464 | 14.271565 / 37.454773 |
| seconds | 16000 | 0 | 0 | 10.358076 | 6.0826139 / 69.215858 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| 0 | 625 | 0.015410647 |
| 1 | 625 | 0.013825724 |
| 2 | 625 | 0.013435059 |
| 3 | 625 | 0.012984534 |
| 4 | 625 | 0.012610434 |
| 5 | 625 | 0.012453778 |
| 6 | 625 | 0.012078032 |
| 7 | 625 | 0.011897155 |
| 8 | 625 | 0.011890788 |
| 9 | 625 | 0.011642271 |
| 10 | 625 | 0.011463126 |
| 11 | 625 | 0.011407739 |
| 12 | 625 | 0.011343611 |
| 13 | 625 | 0.01140452 |
| 14 | 625 | 0.011210119 |
| 15 | 625 | 0.011227215 |
| 16 | 625 | 0.011015365 |
| 17 | 625 | 0.010903672 |
| 18 | 625 | 0.010841212 |
| 19 | 625 | 0.011204489 |
| 20 | 625 | 0.011031738 |
| 21 | 625 | 0.010884838 |
| 22 | 625 | 0.010837297 |
| 23 | 625 | 0.010721675 |
| 24 | 625 | 0.010597326 |
| 25 | 375 | 0.010583586 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 16000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/memory_v1/checkpoints/v1__test01__exp13__run001__step016000 |
| 15000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/memory_v1/checkpoints/v1__test01__exp13__run001__step015000 |
| 14000 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step014000 |
| 13000 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step013000 |
| 12000 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step012000 |
| 11000 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step011000 |
| 10000 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step010000 |
| 9000 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step009000 |
| 8000 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step008000 |
| 7000 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step007000 |
| 6000 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step006000 |
| 4000 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step004000 |
| 2000 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step002000 |
| 46 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step000046 |
| 34 | /nvme2/memory_vla_exp13_retained_checkpoints/v1__test01__exp13__run001__step000034 |

### 闭环评估

- [原始结果](runs/a100/v1__test01__exp13__run001/memory_v1/evaluations/85718b166932cb57/results.json)：结果文件状态 complete，工作台状态 complete；完成 10/10；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/memory_v1/checkpoints/v1__test01__exp13__run001__step016000`。

## v2.1__test01__exp14__run001 / baseline / a100

证据：[清单](runs/a100/v2.1__test01__exp14__run001/baseline/events/ca1b08b235aff1cf5f75-680092cc16ac/MANIFEST.json)、[实际配方与统计](runs/a100/v2.1__test01__exp14__run001/baseline/events/ca1b08b235aff1cf5f75-680092cc16ac/workbench.json)、[最近终态](runs/a100/v2.1__test01__exp14__run001/baseline/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001`；源码：`/nvme3/projects/memory_vla/deployments/v2.1__test01__exp14__run001`；源码 digest：`d6123c2ed1f441fcbdaf7526b8eaf47855ff43ab60a85e02a4d8902778ea9439`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_2_1", "test_id": null, "experiment_id": null, "training_id": "v2.1__test01__exp14__run001", "run": "v2.1__test01__exp14__run001"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B", "label": "V2_1 原始起点", "mode": "fresh", "optimizer_restored": false, "parent": null}

原始指标：已归档；step 范围 1–6000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 6000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/config/web_launch.json"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | /nvme3/data_wyh/outputs/memory_vla/v2_1/experiment14/evidence/preflight-passed-003.json |
| arm | baseline |
| asynchronous_validation | False |
| category | formal_training |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B |
| checkpoint_interval | 1000 |
| created_at | 2026-11-27T00:48:27.609452 |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_task40_v1_200 |
| enqueue | True |
| existing_pids | [] |
| global_decisions | 64 |
| global_windows_per_step | 2 |
| gpus | [0, 1, 2, 3] |
| labels | /nvme3/data_wyh/datasets/v2_1_task40_labels/task40_labels.parquet |
| learning_rate | 1e-05 |
| method | baseline |
| microbatch | 2 |
| naming_schema | v2.1-test-experiment-run-step |
| notes | Confirmed V2.1 Stage1: generic GR00T, 180/20, 6000 updates, original expert; deterministic CUDA and strict four-rank replay passed. |
| preflight_only | False |
| run_id | v2.1__test01__exp14__run001 |
| run_name | v2.1__test01__exp14__run001 |
| seed | 42 |
| share_existing | False |
| source | /nvme3/projects/memory_vla/deployments/v2.1__test01__exp14__run001 |
| stage | stage1 |
| state_weight | 0.01 |
| steps | 6000 |
| task | 40 |
| train_episodes | 180 |
| train_number | 1 |
| training_id | v2.1__test01__exp14__run001 |
| validation_enabled | True |
| validation_episodes | 20 |
| validation_gpu | 未记录 |
| version | v2.1 |
| weak_weight | 0.5 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| fm | 6000 | 0 | 0 | 0.016721486 | 0.0011126471 / 0.35997383 |
| grad_norm | 6000 | 0 | 0 | 0.14294073 | 0.050562318 / 3.2791696 |
| lr | 6000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| peak_allocated_gib | 6000 | 0 | 0 | 30.063813 | 30.060892 / 30.076723 |
| seconds | 6000 | 0 | 0 | 3.5211406 | 0.75060764 / 7.4361713 |
| state | 6000 | 6000 | 0 | 0 | 0 / 0 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| 0 | 1184 | 0.025385419 |
| 1 | 1183 | 0.01565528 |
| 2 | 1186 | 0.01479783 |
| 3 | 1187 | 0.014117461 |
| 4 | 1191 | 0.013735616 |
| 5 | 69 | 0.015733506 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 6000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 |
| 4000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step004000 |
| 2000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step002000 |

### 闭环评估

- [原始结果](runs/a100/v2.1__test01__exp14__run001/baseline/evaluations/66f7c59167f59258/results.json)：结果文件状态 cancelled，工作台状态 cancelled；完成 10/50；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000`。

## v2_1__test02__exp01__run001 / baseline / a100

证据：[清单](runs/a100/v2_1__test02__exp01__run001/baseline/events/51d79243d755c7c37fb3-e2583a8073bf/MANIFEST.json)、[实际配方与统计](runs/a100/v2_1__test02__exp01__run001/baseline/events/51d79243d755c7c37fb3-e2583a8073bf/workbench.json)、[最近终态](runs/a100/v2_1__test02__exp01__run001/baseline/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run001`；源码：`/nvme3/projects/memory_vla/deployments/v2_1__test02__exp01__run001`；源码 digest：`b5d33c67be1f532d1b4bb93ea71ec1a2901f9fe06675c91f5711c531e45c7655`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_2_1", "test_id": null, "experiment_id": null, "training_id": "v2_1__test02__exp01__run001", "run": "v2_1__test02__exp01__run001"}

初始权重 / 恢复：{"checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000", "label": "V2_1 原始起点", "mode": "fresh"}

原始指标：已归档；step 范围 1–3000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 3000；原始配置 steps 3000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run001/config/web_launch.json"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | /nvme3/data_wyh/outputs/memory_vla/v2_1/test02/exp01/evidence/v2_1__test02__exp01__run001__preflight001-preflight.json |
| arm | baseline |
| asynchronous_validation | False |
| category | formal_training |
| checkpoint | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 |
| checkpoint_interval | 1000 |
| created_at | 2026-11-27T12:06:08.170784 |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_task40_v1_200 |
| enqueue | True |
| existing_pids | [3449291, 3449292, 3449293, 3449294] |
| fusion_layers | 0 |
| global_decisions | 64 |
| global_windows_per_step | 2 |
| gpus | [0, 1, 2, 3] |
| labels | /nvme3/data_wyh/datasets/v2_1_task40_labels/task40_labels.parquet |
| learning_rate | 1e-05 |
| method | baseline |
| microbatch | 2 |
| naming_schema | v2_1-test-experiment-run-step |
| notes | User authorized V2_1 Test02/Exp01 continued baseline formal3000; exact real-preflight source; no evaluation dispatch |
| preflight_only | False |
| prior | topology |
| run_id | v2_1__test02__exp01__run001 |
| run_name | v2_1__test02__exp01__run001 |
| seed | 42 |
| share_existing | False |
| source | /nvme3/projects/memory_vla/deployments/v2_1__test02__exp01__run001 |
| stage | continued |
| state_weight | 0.01 |
| steps | 3000 |
| task | 40 |
| train_episodes | 180 |
| train_number | 1 |
| training_id | v2_1__test02__exp01__run001 |
| validation_enabled | True |
| validation_episodes | 20 |
| validation_gpu | 未记录 |
| version | v2_1 |
| weak_weight | 0.5 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| fm | 3000 | 0 | 0 | 0.012714328 | 0.0010176524 / 0.033105513 |
| grad_norm | 3000 | 0 | 0 | 0.11415608 | 0.051884763 / 0.94722146 |
| lr | 3000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| peak_allocated_gib | 3000 | 0 | 0 | 30.063856 | 30.060892 / 30.079653 |
| seconds | 3000 | 0 | 0 | 3.6368866 | 1.3736973 / 6.2966604 |
| state | 3000 | 3000 | 0 | 0 | 0 / 0 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| 0 | 1184 | 0.013218667 |
| 1 | 1183 | 0.012450446 |
| 2 | 633 | 0.012264149 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 3000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run001/run/checkpoints/v2_1__test02__exp01__run001__step003000 |
| 2000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run001/run/checkpoints/v2_1__test02__exp01__run001__step002000 |
| 1000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run001/run/checkpoints/v2_1__test02__exp01__run001__step001000 |
| 10 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run001/run/checkpoints/v2_1__test02__exp01__run001__step000010 |
| 0 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run001/run/checkpoints/v2_1__test02__exp01__run001__step000000 |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。

## v2_1__test02__exp01__run003 / baseline / a100

证据：[清单](runs/a100/v2_1__test02__exp01__run003/baseline/events/120c379b1fa8ccea5279-0f7d425b57c9/MANIFEST.json)、[实际配方与统计](runs/a100/v2_1__test02__exp01__run003/baseline/events/120c379b1fa8ccea5279-0f7d425b57c9/workbench.json)、[最近终态](runs/a100/v2_1__test02__exp01__run003/baseline/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003`；源码：`/nvme3/projects/memory_vla/deployments/v2_1__test02__exp01__run003`；源码 digest：`53a2c0ab6c747c0264988ca0b6c53e12c433cbc7354d6c542bfb95158d818615`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_2_1", "test_id": null, "experiment_id": null, "training_id": "v2_1__test02__exp01__run003", "run": "v2_1__test02__exp01__run003"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B", "label": "V2_1 原始起点", "mode": "fresh", "optimizer_restored": false, "parent": null}

原始指标：已归档；step 范围 10–5000；重复 step 0；非递增转换 0；范围内缺步 4491；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 6000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003/config/web_launch.json"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | /nvme3/data_wyh/outputs/memory_vla/v2_1/test02/exp01/evidence/v2_1__test02__exp01__run003__preflight001-preflight.json |
| accumulation | 8 |
| arm | baseline |
| asynchronous_validation | False |
| category | formal_training |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B |
| checkpoint_interval | 1000 |
| checkpoint_root | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003/run/checkpoints |
| created_at | 2026-11-27T19:39:39.564648 |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_task40_v1_200 |
| enqueue | True |
| existing_pids | [3857420, 4127800] |
| experiment_id | exp01 |
| global_decisions | 64 |
| gpus | [0, 1, 2, 3] |
| learning_rate | 0.0001 |
| method | baseline |
| microbatch | 2 |
| model_version | V_2_1 |
| naming_schema | groot-runs-v3 |
| normalization | guarded |
| notes | User-authorized plan-v005 native_random_v2 Stage1 formal6000 after real four-A100 strict pause/resume gate; then exact step6000 A100 inference and dual4090 dual2 Task40 10 valid episodes; no Stage2 |
| official_root | /nvme3/projects/GR00T/Isaac-GR00T-n1d6-9b37aa1 |
| output | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003 |
| preflight_only | False |
| preflight_steps | 未记录 |
| recipe | native_random_v2 |
| run_id | v2_1__test02__exp01__run003 |
| run_name | v2_1__test02__exp01__run003 |
| scheduler | cosine |
| seed | 42 |
| share_existing | True |
| source | /nvme3/projects/memory_vla/deployments/v2_1__test02__exp01__run003 |
| split | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/data_split.json |
| stage | stage1 |
| steps | 6000 |
| task | 40 |
| test_id | test02 |
| train_episodes | 180 |
| train_number | 3 |
| training_id | v2_1__test02__exp01__run003 |
| training_run | run003 |
| validation_enabled | True |
| validation_episodes | 20 |
| validation_gpu | 未记录 |
| version | V_2_1 |
| video_backend | torchcodec |
| warmup_ratio | 0.05 |
| weight_decay | 1e-05 |
| workers | 2 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| fm | 500 | 0 | 0 | 0.0234422 | 0.0141 / 0.2854 |
| grad_norm | 500 | 0 | 0 | 0.12899624 | 0.047957107 / 1.9101104 |
| lr | 500 | 0 | 0 | 5.9507257e-05 | 3e-06 / 9.9999385e-05 |
| part_loss.base | 500 | 0 | 0 | 0.068813543 | 0.047738814 / 0.18976038 |
| part_loss.left_arm | 500 | 0 | 0 | 0.015006013 | 0.006646777 / 0.1838051 |
| part_loss.left_gripper | 500 | 0 | 0 | 0.0132778 | 0.00029728393 / 1.9039082 |
| part_loss.right_arm | 500 | 0 | 0 | 0.017678443 | 0.0089684398 / 0.14224702 |
| part_loss.right_gripper | 500 | 0 | 0 | 0.033325304 | 0.011681784 / 0.074015673 |
| part_loss.torso | 500 | 0 | 0 | 0.014347502 | 0.0034836093 / 0.4383884 |
| state | 500 | 500 | 0 | 0 | 0 / 0 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 500 | 0.0234422 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 5000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003/run/checkpoints/v2_1__test02__exp01__run003__step005000 |
| 4000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003/run/checkpoints/v2_1__test02__exp01__run003__step004000 |
| 3000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003/run/checkpoints/v2_1__test02__exp01__run003__step003000 |
| 2000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003/run/checkpoints/v2_1__test02__exp01__run003__step002000 |
| 1000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003/run/checkpoints/v2_1__test02__exp01__run003__step001000 |

### 闭环评估

- [原始结果](runs/a100/v2_1__test02__exp01__run003/baseline/evaluations/bbed224e80001c9a/results.json)：结果文件状态 complete，工作台状态 complete；完成 10/10；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003/run/checkpoints/v2_1__test02__exp01__run003__step005000`。

## v2_1__test02__exp01__run003__preflight001 / baseline / a100

证据：[清单](runs/a100/v2_1__test02__exp01__run003__preflight001/baseline/events/31e20d304097534b9bfb-79677fd3d4d3/MANIFEST.json)、[实际配方与统计](runs/a100/v2_1__test02__exp01__run003__preflight001/baseline/events/31e20d304097534b9bfb-79677fd3d4d3/workbench.json)、[最近终态](runs/a100/v2_1__test02__exp01__run003__preflight001/baseline/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003__preflight001`；源码：`/nvme3/projects/memory_vla/deployments/v2_1__test02__exp01__run003__preflight001`；源码 digest：`53a2c0ab6c747c0264988ca0b6c53e12c433cbc7354d6c542bfb95158d818615`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_2_1", "test_id": null, "experiment_id": null, "training_id": "v2_1__test02__exp01__run003__preflight001", "run": "v2_1__test02__exp01__run003__preflight001"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B", "label": "V2_1 原始起点", "mode": "fresh"}

原始指标：已归档；step 范围 1–4；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 4；原始配置 steps 6000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003__preflight001/config/web_launch.json"]

| 参数 | 值 |
| --- | --- |
| accumulation | 8 |
| arm | baseline |
| asynchronous_validation | False |
| category | engineering_preflight |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B |
| checkpoint_interval | 1000 |
| checkpoint_root | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003__preflight001/run/checkpoints |
| created_at | 2026-11-27T19:26:37.323272 |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_task40_v1_200 |
| enqueue | True |
| existing_pids | [3857420, 4127800] |
| experiment_id | exp01 |
| global_decisions | 64 |
| gpus | [0, 1, 2, 3] |
| learning_rate | 0.0001 |
| method | baseline |
| microbatch | 2 |
| model_version | V_2_1 |
| naming_schema | groot-runs-v3 |
| normalization | guarded |
| notes | User-authorized plan-v005 native_random_v2 Stage1 gate: 6000-step scheduler, pause at2 and strict same-run resume to4; no Stage2 |
| official_root | /nvme3/projects/GR00T/Isaac-GR00T-n1d6-9b37aa1 |
| output | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003__preflight001 |
| preflight_only | True |
| preflight_steps | 4 |
| recipe | native_random_v2 |
| run_id | v2_1__test02__exp01__run003__preflight001 |
| run_name | v2_1__test02__exp01__run003__preflight001 |
| scheduler | cosine |
| seed | 42 |
| share_existing | True |
| source | /nvme3/projects/memory_vla/deployments/v2_1__test02__exp01__run003__preflight001 |
| split | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/data_split.json |
| stage | stage1 |
| steps | 6000 |
| task | 40 |
| test_id | test02 |
| train_episodes | 180 |
| train_number | 3 |
| training_id | v2_1__test02__exp01__run003__preflight001 |
| training_run | run003 |
| validation_enabled | True |
| validation_episodes | 20 |
| validation_gpu | 未记录 |
| version | V_2_1 |
| video_backend | torchcodec |
| warmup_ratio | 0.05 |
| weight_decay | 1e-05 |
| workers | 2 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| fm | 4 | 0 | 0 | 0.296125 | 0.2101 / 0.3683 |
| grad_norm | 4 | 0 | 0 | 2.3503545 | 1.8907443 / 2.7595453 |
| lr | 4 | 1 | 0 | 5e-07 | 0 / 1e-06 |
| state | 4 | 4 | 0 | 0 | 0 / 0 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 4 | 未记录 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 4 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003__preflight001/run/checkpoints/v2_1__test02__exp01__run003__preflight001__step000004 |
| 2 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003__preflight001/run/checkpoints/v2_1__test02__exp01__run003__preflight001__step000002 |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。
