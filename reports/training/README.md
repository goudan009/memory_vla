# 训练与评估自动汇总

由 `scripts/training_archive.py` 按固定规则生成，无 LLM 参与。原始数据及 SHA-256 清单见各事件链接。

历史附件不再复制到当前工作树。训练分析报告、最近终态、事件清单、原生评估摘要及现有报告直链仍保留。要查旧附件，可从[固定提交的原目录](https://github.com/goudan009/memory_vla/tree/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training)按原路径打开；[已迁移路径索引](historical_payloads.json)列出每件原始附件的大小和 SHA-256。工作台原有“下载证据包”入口不变。

实时设备占用、训练步数与活动作业以本地工作台为准；此处只归档实验成果。旧设备快照仅作历史记录。

首次安装只补录指定历史 run；随后自动记录工作台新训练及已有训练的完成、暂停、失败、取消事件。
训练显示最近一次归档终态；训练恢复后，等下一个终态再更新。评估独立收录完成、中断、失败和取消的结果，不要求训练已归档。运行中的评估不计作终态。

Loss 为训练记录中的 loss；V2.1 为 fm + 配方 state_weight × state；N1.7 分组 flow MSE 与 Trainer 日志区间 Loss 分列。首尾均值各取最多100条记录，保留重复 step 并报告数量；缺失/非有限值不当作零。epoch 均值不代表完整 epoch。

| 设备 / run / arm | 归档状态 | optimizer step / 当前停止目标 | 首100 Loss | 末100 Loss | 原始记录数 |
| --- | --- | --- | --- | --- | --- |
| [a100/V_12_memory_task40_train01/memory_v1](runs/a100/V_12_memory_task40_train01/memory_v1/training_report.md) | cancelled | 0 / 2 | 未记录 | 未记录 | 0 |
| [a100/V_12_memory_task40_train02/memory_v1](runs/a100/V_12_memory_task40_train02/memory_v1/training_report.md) | cancelled | 0 / 2 | 未记录 | 未记录 | 0 |
| [a100/V_1_bas_task0/baseline](runs/a100/V_1_bas_task0/baseline/training_report.md) | completed | 3000 / 3000 | 0.0025681113 | 0.0021974344 | 3000 |
| [a100/V_1_bas_task21/baseline](runs/a100/V_1_bas_task21/baseline/training_report.md) | completed | 10000 / 10000 | 0.0028270321 | 0.0027013656 | 10000 |
| [a100/V_1_bas_task34/baseline](runs/a100/V_1_bas_task34/baseline/training_report.md) | completed | 3000 / 3000 | 0.0037035249 | 0.0029813396 | 3000 |
| [a100/V_1_bas_task40/baseline](runs/a100/V_1_bas_task40/baseline/training_report.md) | completed | 3000 / 3000 | 0.0029462823 | 0.0034828831 | 3000 |
| [a100/V_1_baseline_task0_34_40_train01/baseline](runs/a100/V_1_baseline_task0_34_40_train01/baseline/training_report.md) | cancelled | 0 / 18000 | 未记录 | 未记录 | 0 |
| [a100/V_1_baseline_task0_34_40_train02/baseline](runs/a100/V_1_baseline_task0_34_40_train02/baseline/training_report.md) | completed | 20000 / 20000 | 0.0094127553 | 0.0060907376 | 20000 |
| [a100/V_1_memory_task0_34_40_train01/memory_v1](runs/a100/V_1_memory_task0_34_40_train01/memory_v1/training_report.md) | cancelled | 0 / 18000 | 未记录 | 未记录 | 0 |
| [a100/V_1_memory_task0_34_40_train02/memory_v1](runs/a100/V_1_memory_task0_34_40_train02/memory_v1/training_report.md) | completed | 20000 / 20000 | 0.044960313 | 0.0091097713 | 20000 |
| [a100/V_1_memory_task40_train02/memory_v1](runs/a100/V_1_memory_task40_train02/memory_v1/training_report.md) | cancelled | 0 / 2 | 未记录 | 未记录 | 0 |
| [a100/b1k2026__v0__v00__train001/baseline](runs/a100/b1k2026__v0__v00__train001/baseline/training_report.md) | complete | 6000 / 6000 | 未记录 | 未记录 | 6000 |
| [a100/b1k2026__v0__v00__train002/baseline](runs/a100/b1k2026__v0__v00__train002/baseline/training_report.md) | complete | 6000 / 6000 | 未记录 | 未记录 | 6000 |
| [a100/b1k2026__v0__v00__train003/baseline](runs/a100/b1k2026__v0__v00__train003/baseline/training_report.md) | failed | 2000 / 6000 | 未记录 | 未记录 | 2000 |
| [a100/b1k2026__v0__v00__train004/baseline](runs/a100/b1k2026__v0__v00__train004/baseline/training_report.md) | complete | 6000 / 6000 | 1.0706615 | 0.044766358 | 6000 |
| [a100/b1k2026__v0__v00__train005/baseline](runs/a100/b1k2026__v0__v00__train005/baseline/training_report.md) | complete | 6000 / 6000 | 1.0202219 | 0.022567322 | 6000 |
| [a100/b1k2026__v0__v00__train005__preflight001/baseline](runs/a100/b1k2026__v0__v00__train005__preflight001/baseline/training_report.md) | complete | 100 / 6000 | 1.0177826 | 1.0177826 | 100 |
| [a100/b1k2026__v0__v00__train005__preflight002/baseline](runs/a100/b1k2026__v0__v00__train005__preflight002/baseline/training_report.md) | complete | 100 / 6000 | 1.0183583 | 1.0183583 | 100 |
| [a100/b1k2026__v0__v00__train005__preflight003/baseline](runs/a100/b1k2026__v0__v00__train005__preflight003/baseline/training_report.md) | complete | 100 / 6000 | 1.0198959 | 1.0198959 | 100 |
| [a100/b1k2026__v0__v00__train005__preflight004/baseline](runs/a100/b1k2026__v0__v00__train005__preflight004/baseline/training_report.md) | complete | 60 / 6000 | 1.0632784 | 1.0632784 | 60 |
| [a100/b1k2026__v0__v00__train005__preflight005/baseline](runs/a100/b1k2026__v0__v00__train005__preflight005/baseline/training_report.md) | complete | 60 / 6000 | 1.064572 | 1.064572 | 60 |
| [a100/b1k2026__v0__v00__train005__preflight006/baseline](runs/a100/b1k2026__v0__v00__train005__preflight006/baseline/training_report.md) | complete | 60 / 6000 | 1.0607894 | 1.0607894 | 60 |
| [a100/b1k2026__v0__v00__train006/baseline](runs/a100/b1k2026__v0__v00__train006/baseline/training_report.md) | paused | 12000 / 20000 | 1.0025057 | 0.018920076 | 12000 |
| [a100/b1k2026__v0__v00__train006__correction001/baseline](runs/a100/b1k2026__v0__v00__train006__correction001/baseline/training_report.md) | complete | 12000 / 12000 | 0.022002038 | 0.017031504 | 6000 |
| [a100/b1k2026__v0__v00__train006__preflight001/baseline](runs/a100/b1k2026__v0__v00__train006__preflight001/baseline/training_report.md) | complete | 80 / 6000 | 1.0522225 | 1.0522225 | 80 |
| [a100/b1k2026__v0__v00__train007/baseline](runs/a100/b1k2026__v0__v00__train007/baseline/training_report.md) | complete | 12000 / 12000 | 1.0268212 | 0.013230518 | 12000 |
| [a100/b1k2026__v0__v00__train007__append001/baseline](runs/a100/b1k2026__v0__v00__train007__append001/baseline/training_report.md) | complete | 12000 / 12000 | 0.018553473 | 0.013230518 | 6000 |
| [a100/b1k2026__v0__v00__train008/baseline](runs/a100/b1k2026__v0__v00__train008/baseline/training_report.md) | paused | 20000 / 24000 | 0.9956205 | 0.010758783 | 20000 |
| [a100/b1k2026__v0__v00__train009/baseline](runs/a100/b1k2026__v0__v00__train009/baseline/training_report.md) | complete | 20000 / 20000 | 1.058925 | 0.01416362 | 20000 |
| [a100/b1k2026__v0__v00__train009__append001/baseline](runs/a100/b1k2026__v0__v00__train009__append001/baseline/training_report.md) | paused | 33766 / 40000 | 0.014564642 | 0.015583086 | 13766 |
| [a100/b1k2026__v0__v00__train009__correction001/baseline](runs/a100/b1k2026__v0__v00__train009__correction001/baseline/training_report.md) | complete | 40000 / 40000 | 0.015016229 | 0.013098349 | 20000 |
| [a100/b1k2026__v0__v00__train021/baseline](runs/a100/b1k2026__v0__v00__train021/baseline/training_report.md) | complete | 20000 / 20000 | 1.0190859 | 0.016845114 | 20000 |
| [a100/b1k2026__v0__v01__train001/baseline](runs/a100/b1k2026__v0__v01__train001/baseline/training_report.md) | complete | 20000 / 20000 | 1.0180957 | 0.015523945 | 20000 |
| [a100/b1k2026__v0__v01__train002/baseline](runs/a100/b1k2026__v0__v01__train002/baseline/training_report.md) | paused | 1770 / 20000 | 1.0186309 | 0.052893719 | 1770 |
| [a100/b1k2026__v0__v02__train001/baseline](runs/a100/b1k2026__v0__v02__train001/baseline/training_report.md) | complete | 2000 / 2000 | 0.0153761 | 0.015536697 | 2000 |
| [a100/v1__test01__exp12__run001/memory_v1](runs/a100/v1__test01__exp12__run001/memory_v1/training_report.md) | cancelled | 0 / 2 | 未记录 | 未记录 | 0 |
| [a100/v1__test01__exp12__run005/memory_v1](runs/a100/v1__test01__exp12__run005/memory_v1/training_report.md) | completed | 6000 / 6000 | 0.015162981 | 0.0069884647 | 6000 |
| [a100/v1__test01__exp13__run001/memory_v1](runs/a100/v1__test01__exp13__run001/memory_v1/training_report.md) | completed | 16000 / 16000 | 0.018298337 | 0.010263368 | 16000 |
| [a100/v2.1__test01__exp14__run001/baseline](runs/a100/v2.1__test01__exp14__run001/baseline/training_report.md) | completed | 6000 / 6000 | 0.080086173 | 0.014469525 | 6000 |
| [a100/v2_1__test02__exp01__run001/baseline](runs/a100/v2_1__test02__exp01__run001/baseline/training_report.md) | completed | 3000 / 3000 | 0.014303987 | 0.011696154 | 3000 |
| [a100/v2_1__test02__exp01__run003/baseline](runs/a100/v2_1__test02__exp01__run003/baseline/training_report.md) | paused | 5000 / 6000 | 0.037762 | 0.016921 | 500 |
| [a100/v2_1__test02__exp01__run003__preflight001/baseline](runs/a100/v2_1__test02__exp01__run003__preflight001/baseline/training_report.md) | completed | 4 / 4 | 未记录 | 未记录 | 4 |

## 历史源码归档

仅 34 个原始清单、源码和指标均经核对的历史训练事件纳入归档。归档对象是事件清单下的 source/ 源码副本；保留原始训练和评估记录、报告、清单、指标分片及 source/web_source_manifest.json。另有 30 个旧事件缺少原始 recorded/flow_loss_curves.svg，不纳入本次迁移。

[固定历史版本](https://github.com/goudan009/memory_vla/tree/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training)保有原路径及全部源码，请按[事件索引](source_archive.json)定位。工作台继续使用原「证据导出」入口；已移出的源码由逐文件校验的本地离线缓存补齐。

部署分两步：先保留原路径，部署兼容读取并在工作台主机运行 **python scripts/training_archive.py --prepare-source-cache**；核对原事件清单、缓存 SHA-256 和历史导出后，才允许切换到移出源码的提交。缓存未就绪或任一读回不符，停在保留原路径的版本，不运行清理。

## 闭环评估总表

覆盖本机 `evaluation/V_*/` 下的终态结果，包括历史训练和身份未完整记录的评估。未记录字段保留为空缺，不推断归属。中断作业的已完成回合与计划回合分别列出。

| 评估 / 原始数据 | 训练 run | checkpoint | 结果状态 / 工作台状态 | job ID | 完成 / 计划回合 | 成功 / 有效回合 | 平均任务进度（原值） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [evaluation/V_1/memory/a6000_task40_eval10/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/0195dd7c8deb64e9/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-004000 | complete / complete | 9181724ab74d | 10 / 10 | 0 / 10 | 42.5 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval03/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/04a5d0a90ede32a6/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_1/memory/a6000_task40_eval07/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/09401d5ed6c328e8/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-003000 | complete / complete | 85cd4a2ab188 | 10 / 10 | 0 / 10 | 38.75 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval06/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/0a74a14d6f11b340/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_1/memory/a6000_task40_eval08/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/0b127bf909578176/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-003000 | complete / complete | e6cb8bdcf7c7 | 10 / 10 | 0 / 10 | 40 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/0ee72f62fbbb8406/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_1/baseline/groot_task21_1/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/1011d2a5f9c73a71/results.json) | 未记录 | 未记录 | interrupted / 未记录 | 未记录 | 4 / 10 | 0 / 4 | 17.857143 |
| [evaluation/V_1/official/task40_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/17440125718730e3/results.json) | 未记录 | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k | complete / complete | ef1df88156ef | 10 / 10 | 0 / 10 | 37.5 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval04/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/23a246d9a3a01a1a/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_1/memory/a6000_task40_eval05/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/2514585a5d70e5e3/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-002000 | complete / complete | 63763ccbfb97 | 10 / 10 | 0 / 10 | 38.75 |
| [evaluation/V_1/baseline/groot_task0_1/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/298ec0633169c701/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 30 |
| [evaluation/V_1/official_initial/task0_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/2daccb760177db6f/results.json) | 未记录 | /nvme3/projects/memory_vla/checkpoints/groot_n1d6_behavior1k | complete / 未记录 | 未记录 | 1 / 1 | 0 / 1 | 66.666667 |
| [evaluation/V_1/ablation_eps12/task40_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/316635f3b98c1758/results.json) | V_1_ablation_eps12_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_ablation_eps12_task40_train01/memory_v1/checkpoints/step-004000 | complete / 未记录 | 未记录 | 10 / 10 | 1 / 10 | 35 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval02/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/3f4c7392fde70509/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_0/baseline/groot_task0_1/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/411c6b8aa24d66ea/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 36.666667 |
| [evaluation/V_1/memory/a6000_task40_eval06/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/4eb68454ba149939/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-002000 | complete / complete | c52e726ca9ba | 10 / 10 | 0 / 10 | 42.5 |
| [evaluation/V_1/ablation_eps12/a6000_task40_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/51c0aaf448c20a69/results.json) | V_1_ablation_eps12_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_ablation_eps12_task40_train01/memory_v1/checkpoints/step-000300 | complete / complete | 90d4f9da50ba | 10 / 10 | 0 / 10 | 47.5 |
| [evaluation/V_1/official/a6000_task40_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/537fde5b6d9917ec/results.json) | 未记录 | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k | complete / complete | 1b34709de3b4 | 10 / 10 | 0 / 10 | 45 |
| [evaluation/V_1/memory_ex1/task34_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/621b5f083bdac418/results.json) | V_1_memory_task0_34_40_train02 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000 | complete / complete | c854e29ff9ea | 10 / 10 | 0 / 10 | 7.5 |
| [evaluation/V_1/ablation_eps12/a6000_task40_eval03/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/63a7eab26b811c19/results.json) | V_1_ablation_eps12_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_ablation_eps12_task40_train01/memory_v1/checkpoints/step-004000 | complete / complete | 763498995512 | 10 / 10 | 0 / 10 | 42.5 |
| [evaluation/V_1/experment_1/groot_task21_1/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/65c4d17e9c835d81/results.json) | 未记录 | 未记录 | interrupted / 未记录 | 未记录 | 4 / 10 | 0 / 4 | 17.857143 |
| [evaluation/V_2_1/baseline/task40_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/66f7c59167f59258/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | cancelled / cancelled | a307b9229a19 | 10 / 50 | 0 / 10 | 45 |
| [evaluation/V_1/memory/task34_eval02/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/67df7e16ee2314f7/results.json) | V_1_mem_task34 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_mem_task34/memory_v1/checkpoints/step-003000 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 25 |
| [evaluation/V_1/memory/a6000_task40_eval04/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/681db8d33b7ef5e8/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-002000 | complete / complete | 93b7c341ee3c | 10 / 10 | 0 / 10 | 47.5 |
| [evaluation/V_2_1/ablation_action_fault/task40_eval05/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/6b4a3eab8a9a0b02/results.json) | v2.1__test01__exp14__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000 | complete / 未记录 | 未记录 | 4 / 4 | 0 / 0 | 12.5 |
| [evaluation/V_1/memory/task40_eval14/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/6bcd6e21f4b9fdc5/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-004000 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 46.25 |
| [evaluation/V_1/memory/a6000_task40_eval03/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/6f7640c6eceac805/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-001000 | complete / complete | a78f45d6088d | 10 / 10 | 0 / 10 | 42.5 |
| [evaluation/V_1/memory/task40_eval15/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/85718b166932cb57/results.json) | v1__test01__exp13__run001 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/memory_v1/checkpoints/v1__test01__exp13__run001__step016000 | complete / complete | 6f32f5b13ab3 | 10 / 10 | 0 / 10 | 22.5 |
| [evaluation/V_1/baseline/task34_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/8cdc10c0698fa8be/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 20 |
| [evaluation/V_1/official/task40_eval02/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/9796e273fe322fe7/results.json) | 未记录 | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k | complete / complete | f7880843345d | 10 / 10 | 0 / 10 | 42.5 |
| [evaluation/V_1/memory_office/task40_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/9fea9047a06e778a/results.json) | v1__test01__exp12__run005 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step006000 | complete / complete | b5e45aa5f040 | 10 / 10 | 0 / 10 | 32.5 |
| [evaluation/V_1/baseline_ex1/task0_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/adacd159015ff796/results.json) | V_1_baseline_task0_34_40_train02 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-002000 | complete / complete | 2760c8694fc4 | 10 / 10 | 0 / 10 | 23.333333 |
| [evaluation/V_1/memory/task40_eval13/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/afe93758993e2bfa/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-004000 | complete / complete | 5ac05b9e1822 | 10 / 10 | 0 / 10 | 50 |
| [evaluation/V_1/official/task40_eval03/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/b776e8d1d7be765c/results.json) | 未记录 | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k | complete / complete | 376356328af7 | 10 / 10 | 0 / 10 | 35 |
| [evaluation/V_1/memory/a6000_task40_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/b89a3a1f1ddba136/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-000300 | complete / complete | 63fa59aa7814 | 10 / 10 | 0 / 10 | 38.75 |
| [evaluation/V_2_1/baseline/task40_eval02/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/bbed224e80001c9a/results.json) | v2_1__test02__exp01__run003 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003/run/checkpoints/v2_1__test02__exp01__run003__step005000 | complete / complete | fd6adbb87f7d | 10 / 10 | 0 / 10 | 22.5 |
| [evaluation/V_0/baseline/groot_task21_1/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/c4b95b34d4853c46/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 34.761905 |
| [evaluation/V_1/memory_ex1/task0_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/c84432c641387f00/results.json) | V_1_memory_task0_34_40_train02 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 30 |
| [evaluation/V_1/memory/a6000_task40_eval09/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/ca164cec7c589794/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-003000 | complete / complete | 15d25a20d819 | 10 / 10 | 0 / 10 | 46.25 |
| [evaluation/V_1/baseline_ex1/task0_eval02/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/cec3f39b9508a8d8/results.json) | V_1_baseline_task0_34_40_train02 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 23.333333 |
| [evaluation/V_1/memory/a6000_task40_eval02/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/d9ac5b9d4db6a196/results.json) | V_2_memory_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_2_memory_task40_train01/memory_v1/checkpoints/step-000300 | complete / complete | f7865372ab0e | 10 / 10 | 0 / 10 | 45 |
| [evaluation/V_1/official/task0_eval01/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/e20b7cfc9895b3f0/results.json) | official_baseline_task0_34_40_1000 | /nvme3/projects/memory_vla/outputs/official_baseline_task0_34_40_1000/checkpoint-1000 | complete / 未记录 | 未记录 | 1 / 1 | 0 / 1 | 33.333333 |
| [evaluation/V_1/ablation_eps12/a6000_task40_eval02/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/e2a6d9615a50dce5/results.json) | V_1_ablation_eps12_task40_train01 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_ablation_eps12_task40_train01/memory_v1/checkpoints/step-002000 | complete / complete | cb52d2dbded4 | 10 / 10 | 0 / 10 | 43.75 |
| [evaluation/V_1/baseline_ex1/task0_eval03/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/eadd60eed01eead0/results.json) | V_1_baseline_task0_34_40_train02 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 43.333333 |
| [evaluation/V_0/baseline/groot_task22_1/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/fa1d752da59738bb/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 20.666667 |
| [evaluation/V_0/baseline/groot_task34_1/results.json](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/fa77092b6350fd5b/results.json) | 未记录 | 未记录 | complete / 未记录 | 未记录 | 10 / 10 | 0 / 10 | 30 |

## V_12_memory_task40_train01 / memory_v1 / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_12_memory_task40_train01/memory_v1/events/571709050dba0ac3b3cf-d0779de14a6e/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_12_memory_task40_train01/memory_v1/events/571709050dba0ac3b3cf-d0779de14a6e/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_12_memory_task40_train01/memory_v1/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_12_memory_task40_train01`；源码：`/nvme3/projects/memory_vla/deployments/V_12_memory_task40_train01`；源码 digest：`4f38d9509434583af69dc1992b2e364fbefbf841530199604120234d6868d2b7`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": "test01", "experiment_id": "exp12", "training_id": "V_12_memory_task40_train01", "run": "V_12_memory_task40_train01"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_12_memory_task40_train01/config/web_launch.json"}

原始指标：未找到；step 范围 None–None；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 2；原始配置 steps 2。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_12_memory_task40_train01/config/web_launch.json"]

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
| gradient_checkpointing | False |
| image_augmentation | True |
| learning_rate | 0.0001 |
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
| seed | 42 |
| steps | 2 |
| stop_after_step | 未记录 |
| tasks | [40] |
| train_episodes | 200 |
| training_protocol | memoryvla_openvla_b1k_v1 |
| validation_enabled | False |
| validation_episodes | 0 |
| validation_gpu | 未记录 |
| validation_interval | 1000 |
| warmup_steps | 300 |
| weight_decay | 1e-05 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。

## V_12_memory_task40_train02 / memory_v1 / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_12_memory_task40_train02/memory_v1/events/a7d28794c4bcead47bae-ce90b1c1d6c8/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_12_memory_task40_train02/memory_v1/events/a7d28794c4bcead47bae-ce90b1c1d6c8/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_12_memory_task40_train02/memory_v1/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_12_memory_task40_train02`；源码：`/nvme3/projects/memory_vla/deployments/V_12_memory_task40_train02`；源码 digest：`dd002d8f96e4cf2cffb7fb4e96895d730a7db4268886aedaefc24b793b76379d`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": "test01", "experiment_id": "exp12", "training_id": "V_12_memory_task40_train02", "run": "V_12_memory_task40_train02"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_12_memory_task40_train02/config/web_launch.json"}

原始指标：未找到；step 范围 None–None；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 2；原始配置 steps 2。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_12_memory_task40_train02/config/web_launch.json"]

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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。

## V_1_bas_task0 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task0/baseline/events/5dfa2912b231e46c7447-73370ce0d028/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task0/baseline/events/5dfa2912b231e46c7447-73370ce0d028/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task0/baseline/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0`；源码：`/nvme3/projects/memory_vla/deployments/20261110_task0_baseline_resume_5000`；源码 digest：`None`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": null, "experiment_id": null, "training_id": "V_1_bas_task0", "run": "V_1_bas_task0"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "resume", "optimizer_restored": true, "resume_checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/baseline/checkpoints/step-001000", "resume_record": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/baseline/config/resume-step-001000.json", "resume_step": 1000, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/baseline/config/ddp.json"}

原始指标：已归档；step 范围 1–3000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 3000；原始配置 steps 1000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/baseline/config/ddp.json"]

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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| decisions_per_second_end_to_end | 3000 | 0 | 0 | 31.857747 | 14.883831 / 40.317756 |
| gradient_norm | 3000 | 0 | 0 | 0.044994053 | 0.010754118 / 1.2700242 |
| loss | 3000 | 0 | 0 | 0.0030315323 | 0.00026945632 / 0.016092368 |
| peak_allocated_gib | 3000 | 0 | 0 | 33.131573 | 25.900743 / 33.135677 |
| seconds | 3000 | 0 | 0 | 3.1822618 | 2.3810849 / 6.1027298 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| 0 | 469 | 0.0035333206 |
| 1 | 469 | 0.0032818867 |
| 2 | 469 | 0.0030592027 |
| 3 | 469 | 0.0029766949 |
| 4 | 469 | 0.0028822914 |
| 5 | 469 | 0.0028170332 |
| 6 | 186 | 0.0021206743 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 3000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task0/baseline/checkpoints/step-003000 |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。

## V_1_bas_task21 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task21/baseline/events/beb92da0fd21450178ec-d3a5b048e156/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task21/baseline/events/beb92da0fd21450178ec-d3a5b048e156/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task21/baseline/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21`；源码：`/nvme3/projects/memory_vla/deployments/20261109_2100_task21_ddp_async_s42_2plus2_r2`；源码 digest：`None`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": null, "experiment_id": null, "training_id": "V_1_bas_task21", "run": "V_1_bas_task21"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "resume", "optimizer_restored": true, "resume_checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/checkpoints/step-001000", "resume_record": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/config/resume-step-001000.json", "resume_step": 1000, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/config/ddp.json"}

原始指标：已归档；step 范围 1–10000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 10000；原始配置 steps 10000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/config/ddp.json"]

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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| decisions_per_second_end_to_end | 10000 | 0 | 0 | 21.791341 | 10.579424 / 31.186905 |
| gradient_norm | 10000 | 0 | 0 | 0.086651879 | 0.015815213 / 13.375723 |
| loss | 10000 | 0 | 0 | 0.0029589457 | 0.00013547612 / 0.033106395 |
| peak_allocated_gib | 10000 | 0 | 0 | 33.109565 | 25.875687 / 33.110905 |
| seconds | 10000 | 0 | 0 | 2.9704611 | 2.0521433 / 3.829083 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| 0 | 6630 | 0.0029344111 |
| 1 | 3370 | 0.0030072139 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 10000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/checkpoints/step-010000 |
| 2000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task21/baseline/checkpoints/step-002000 |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。

## V_1_bas_task34 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task34/baseline/events/344dd6934fc5f791a802-a2ccfa3f9801/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task34/baseline/events/344dd6934fc5f791a802-a2ccfa3f9801/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task34/baseline/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task34`；源码：`/nvme3/projects/memory_vla/deployments/V_1_task34_bas`；源码 digest：`a0444a249a1061c30604df10719fc7beddf055b94b6a55b5d3962c160e5944fd`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": null, "experiment_id": null, "training_id": "V_1_bas_task34", "run": "V_1_bas_task34"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task34/baseline/config/ddp.json"}

原始指标：已归档；step 范围 1–3000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 3000；原始配置 steps 3000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task34/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task34/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task34/baseline/config/ddp.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k |
| checkpoint_interval | 1000 |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_task34_v1_200 |
| frozen_eagle | True |
| global_decisions_max | 128 |
| global_windows_per_step | 4 |
| gpus | 1,2 |
| learning_rate | 1e-05 |
| microbatch | 4 |
| original_steps | 3000 |
| seed | 42 |
| steps | 3000 |
| stop_after_step | 未记录 |
| tasks | [34] |
| train_episodes | 180 |
| validation_enabled | 未记录 |
| validation_episodes | 20 |
| validation_gpu | 0 |
| validation_interval | 1000 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| decisions_per_second_end_to_end | 3000 | 0 | 0 | 19.3545 | 6.399159 / 30.269205 |
| gradient_norm | 3000 | 0 | 0 | 0.045593375 | 0.012628648 / 0.6696884 |
| loss | 3000 | 0 | 0 | 0.0029290063 | 0.0004536235 / 0.012461261 |
| peak_allocated_gib | 3000 | 0 | 0 | 33.126119 | 25.896906 / 33.128536 |
| seconds | 3000 | 0 | 0 | 6.5783274 | 2.965416 / 9.912076 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| 0 | 399 | 0.0031641011 |
| 1 | 399 | 0.0030681907 |
| 2 | 399 | 0.0029553525 |
| 3 | 399 | 0.0029188804 |
| 4 | 399 | 0.0028910128 |
| 5 | 399 | 0.0027526045 |
| 6 | 399 | 0.0027008649 |
| 7 | 207 | 0.0030293094 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 3000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task34/baseline/checkpoints/step-003000 |
| 2000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task34/baseline/checkpoints/step-002000 |
| 1000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task34/baseline/checkpoints/step-001000 |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。

## V_1_bas_task40 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task40/baseline/events/a6058ab2ece50dab56eb-a833e59db426/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task40/baseline/events/a6058ab2ece50dab56eb-a833e59db426/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_bas_task40/baseline/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task40`；源码：`/nvme3/projects/memory_vla/deployments/V_1_task40_bas`；源码 digest：`a0444a249a1061c30604df10719fc7beddf055b94b6a55b5d3962c160e5944fd`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": null, "experiment_id": null, "training_id": "V_1_bas_task40", "run": "V_1_bas_task40"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task40/baseline/config/ddp.json"}

原始指标：已归档；step 范围 1–3000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 3000；原始配置 steps 3000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task40/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task40/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task40/baseline/config/ddp.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k |
| checkpoint_interval | 1000 |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_task40_v1_200 |
| frozen_eagle | True |
| global_decisions_max | 128 |
| global_windows_per_step | 4 |
| gpus | 1,2 |
| learning_rate | 1e-05 |
| microbatch | 4 |
| original_steps | 3000 |
| seed | 42 |
| steps | 3000 |
| stop_after_step | 未记录 |
| tasks | [40] |
| train_episodes | 180 |
| validation_enabled | 未记录 |
| validation_episodes | 20 |
| validation_gpu | 0 |
| validation_interval | 1000 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| decisions_per_second_end_to_end | 3000 | 0 | 0 | 19.525821 | 11.715487 / 29.000733 |
| gradient_norm | 3000 | 0 | 0 | 0.048223946 | 0.017373728 / 0.72106588 |
| loss | 3000 | 0 | 0 | 0.0035039621 | 0.0004153729 / 0.012891779 |
| peak_allocated_gib | 3000 | 0 | 0 | 33.128144 | 25.900713 / 33.130558 |
| seconds | 3000 | 0 | 0 | 6.5793604 | 4.045949 / 9.3466816 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| 0 | 544 | 0.0037332175 |
| 1 | 544 | 0.0036235796 |
| 2 | 544 | 0.0035375955 |
| 3 | 544 | 0.0034859188 |
| 4 | 544 | 0.0033134623 |
| 5 | 280 | 0.0031659765 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 3000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_bas_task40/baseline/checkpoints/step-003000 |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。

## V_1_baseline_task0_34_40_train01 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_baseline_task0_34_40_train01/baseline/events/a148bf84ebb3b97dcd28-1693decb4b35/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_baseline_task0_34_40_train01/baseline/events/a148bf84ebb3b97dcd28-1693decb4b35/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_baseline_task0_34_40_train01/baseline/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train01`；源码：`None`；源码 digest：`d1c9b60286daab93050aa22e36d17cec976439669aec00dde2f7f86d3b6e3ea3`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": null, "experiment_id": null, "training_id": "V_1_baseline_task0_34_40_train01", "run": "V_1_baseline_task0_34_40_train01"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train01/config/web_launch.json"}

原始指标：未找到；step 范围 None–None；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 18000；原始配置 steps 18000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train01/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train01/config/ddp_launch.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_tasks0_34_40_v1_600 |
| global_decisions_max | 128 |
| global_windows_per_step | 4 |
| gpus | 0,1 |
| learning_rate | 1e-05 |
| microbatch | 4 |
| original_steps | 18000 |
| seed | 42 |
| steps | 18000 |
| stop_after_step | 未记录 |
| tasks | [0, 34, 40] |
| train_episodes | 540 |
| validation_enabled | 未记录 |
| validation_episodes | 60 |
| validation_gpu | 0 |
| validation_interval | 3000 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。

## V_1_baseline_task0_34_40_train02 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_baseline_task0_34_40_train02/baseline/events/b6c7f586d8a75220400d-55f9a564b2be/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_baseline_task0_34_40_train02/baseline/events/b6c7f586d8a75220400d-55f9a564b2be/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_baseline_task0_34_40_train02/baseline/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02`；源码：`/nvme3/projects/memory_vla/deployments/V_1_baseline_task0_34_40_train02`；源码 digest：`a8e963f4fce5120001d78d82173b687c3a05b670147fd61fce07b1e82c53ad0e`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": null, "experiment_id": null, "training_id": "V_1_baseline_task0_34_40_train02", "run": "V_1_baseline_task0_34_40_train02"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B", "label": "官方 GR00T N1.6-3B · 通用预训练", "mode": "resume", "optimizer_restored": true, "resume_checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-002000", "resume_record": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/config/web_resume_latest.json", "resume_step": 2000, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/config/ddp.json"}

原始指标：已归档；step 范围 1–20000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 20000；原始配置 steps 20000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/config/ddp.json"]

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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| decisions_per_second_end_to_end | 20000 | 0 | 0 | 43.370232 | 2.8309409 / 51.755843 |
| gradient_norm | 20000 | 0 | 0 | 0.080085942 | 0.017892089 / 1.2521887 |
| loss | 20000 | 0 | 0 | 0.0067718632 | 0.00017961173 / 0.030764407 |
| peak_allocated_gib | 20000 | 0 | 0 | 33.134677 | 25.900713 / 33.135681 |
| seconds | 20000 | 0 | 0 | 2.9550444 | 0.70647889 / 6.6455755 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| 0 | 20000 | 0.0067718632 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 20000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000 |

### 闭环评估

- [原始结果](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/adacd159015ff796/results.json)：结果文件状态 complete，工作台状态 complete；完成 10/10；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-002000`。
- [原始结果](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/cec3f39b9508a8d8/results.json)：结果文件状态 complete，工作台状态 未记录；完成 10/10；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000`。
- [原始结果](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/eadd60eed01eead0/results.json)：结果文件状态 complete，工作台状态 未记录；完成 10/10；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_baseline_task0_34_40_train02/baseline/checkpoints/step-020000`。

## V_1_memory_task0_34_40_train01 / memory_v1 / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_memory_task0_34_40_train01/memory_v1/events/0a1d8c5df7b9f2b9cfed-7ef7ddeef7cb/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_memory_task0_34_40_train01/memory_v1/events/0a1d8c5df7b9f2b9cfed-7ef7ddeef7cb/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_memory_task0_34_40_train01/memory_v1/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train01`；源码：`None`；源码 digest：`d1c9b60286daab93050aa22e36d17cec976439669aec00dde2f7f86d3b6e3ea3`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": null, "experiment_id": null, "training_id": "V_1_memory_task0_34_40_train01", "run": "V_1_memory_task0_34_40_train01"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train01/config/web_launch.json"}

原始指标：未找到；step 范围 None–None；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 18000；原始配置 steps 18000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train01/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train01/config/ddp_launch.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_tasks0_34_40_v1_600 |
| global_decisions_max | 128 |
| global_windows_per_step | 4 |
| gpus | 2,3 |
| learning_rate | 1e-05 |
| microbatch | 4 |
| original_steps | 18000 |
| seed | 42 |
| steps | 18000 |
| stop_after_step | 未记录 |
| tasks | [0, 34, 40] |
| train_episodes | 540 |
| validation_enabled | 未记录 |
| validation_episodes | 60 |
| validation_gpu | 3 |
| validation_interval | 3000 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。

## V_1_memory_task0_34_40_train02 / memory_v1 / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_memory_task0_34_40_train02/memory_v1/events/917924d34a62e98164f3-76b02af69d80/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_memory_task0_34_40_train02/memory_v1/events/917924d34a62e98164f3-76b02af69d80/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_memory_task0_34_40_train02/memory_v1/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02`；源码：`/nvme3/projects/memory_vla/deployments/V_1_memory_task0_34_40_train02`；源码 digest：`eb6e96a62f69ede53ad04bcad07b2e17e5a346985464024257a60ff79f9443f5`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": null, "experiment_id": null, "training_id": "V_1_memory_task0_34_40_train02", "run": "V_1_memory_task0_34_40_train02"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B", "label": "官方 GR00T N1.6-3B · 通用预训练", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/config/ddp.json"}

原始指标：已归档；step 范围 1–20000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 20000；原始配置 steps 20000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/config/ddp.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B |
| checkpoint_interval | 1000 |
| dataset | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/dataset |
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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| decisions_per_second_end_to_end | 20000 | 0 | 0 | 32.876026 | 2.4735809 / 45.725387 |
| gradient_norm | 20000 | 0 | 0 | 0.13726694 | 0.034705389 / 4.9437265 |
| loss | 20000 | 0 | 0 | 0.01142767 | 0.00053398067 / 0.20418841 |
| memory_gradients.cognitive.gate_fusion_blocks.proj.bias | 20000 | 0 | 0 | 0.00028997533 | 1.6266418e-05 / 0.015822032 |
| memory_gradients.cognitive.gate_fusion_blocks.proj.weight | 20000 | 0 | 0 | 0.057348908 | 0.0031898092 / 3.1240361 |
| memory_gradients.cognitive.retrieval_blocks.0.attn_norm.bias | 20000 | 0 | 0 | 8.474096e-05 | 3.9304009e-06 / 0.006780724 |
| memory_gradients.cognitive.retrieval_blocks.0.attn_norm.weight | 20000 | 0 | 0 | 7.2158686e-05 | 2.8805011e-06 / 0.0042446363 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn.0.bias | 20000 | 0 | 0 | 2.4930801e-05 | 9.501685e-07 / 0.0023526831 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn.0.weight | 20000 | 0 | 0 | 0.00112849 | 4.3225155e-05 / 0.1062875 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn.2.bias | 20000 | 0 | 0 | 8.3188664e-05 | 3.9631468e-06 / 0.0066492702 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn.2.weight | 20000 | 0 | 0 | 0.0017635355 | 5.5943583e-05 / 0.20103414 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn_norm.bias | 20000 | 0 | 0 | 0.00010812578 | 6.3275061e-06 / 0.0067999144 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn_norm.weight | 20000 | 0 | 0 | 8.2477066e-05 | 3.3682356e-06 / 0.0068739788 |
| memory_gradients.cognitive.retrieval_blocks.0.k_proj.bias | 20000 | 0 | 0 | 1.5973864e-11 | 4.7246668e-15 / 1.4471249e-07 |
| memory_gradients.cognitive.retrieval_blocks.0.k_proj.weight | 20000 | 0 | 0 | 4.0926528e-06 | 7.9738375e-13 / 0.040370103 |
| memory_gradients.cognitive.retrieval_blocks.0.q_proj.bias | 20000 | 0 | 0 | 2.0055137e-08 | 1.5328323e-15 / 0.00019853868 |
| memory_gradients.cognitive.retrieval_blocks.0.q_proj.weight | 20000 | 0 | 0 | 3.9144557e-06 | 7.7903396e-13 / 0.038650144 |
| memory_gradients.cognitive.retrieval_blocks.0.v_proj.bias | 20000 | 0 | 0 | 1.6749021e-05 | 7.1744211e-07 / 0.0014637455 |
| memory_gradients.cognitive.retrieval_blocks.0.v_proj.weight | 20000 | 0 | 0 | 0.0032792305 | 0.00014040602 / 0.18915154 |
| memory_gradients.cognitive.retrieval_blocks.1.attn_norm.bias | 20000 | 0 | 0 | 0.00028270288 | 1.9301084e-05 / 0.012097776 |
| memory_gradients.cognitive.retrieval_blocks.1.attn_norm.weight | 20000 | 0 | 0 | 0.00023312359 | 1.2459335e-05 / 0.012771117 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn.0.bias | 20000 | 0 | 0 | 7.0036011e-05 | 3.7033872e-06 / 0.0042643799 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn.0.weight | 20000 | 0 | 0 | 0.0031698145 | 0.00016795639 / 0.19254583 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn.2.bias | 20000 | 0 | 0 | 0.00027979859 | 1.9358336e-05 / 0.012001419 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn.2.weight | 20000 | 0 | 0 | 0.0082589182 | 0.00069713121 / 0.36638823 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn_norm.bias | 20000 | 0 | 0 | 0.00065237359 | 6.7093497e-05 / 0.012178425 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn_norm.weight | 20000 | 0 | 0 | 0.00034671544 | 2.4547708e-05 / 0.011887486 |
| memory_gradients.cognitive.retrieval_blocks.1.k_proj.bias | 20000 | 0 | 0 | 2.7473711e-08 | 5.7779015e-10 / 1.7218451e-06 |
| memory_gradients.cognitive.retrieval_blocks.1.k_proj.weight | 20000 | 0 | 0 | 0.00093937404 | 4.3042278e-06 / 0.052765906 |
| memory_gradients.cognitive.retrieval_blocks.1.q_proj.bias | 20000 | 0 | 0 | 1.4421707e-05 | 1.1190568e-07 / 0.00089232891 |
| memory_gradients.cognitive.retrieval_blocks.1.q_proj.weight | 20000 | 0 | 0 | 0.00065364322 | 5.0706039e-06 / 0.040323809 |
| memory_gradients.cognitive.retrieval_blocks.1.v_proj.bias | 20000 | 0 | 0 | 0.00010762377 | 6.3186658e-06 / 0.0067868498 |
| memory_gradients.cognitive.retrieval_blocks.1.v_proj.weight | 20000 | 0 | 0 | 0.01778176 | 0.0010678038 / 0.8074047 |
| memory_gradients.cognitive.timestep_encoder.mlp.0.bias | 20000 | 0 | 0 | 4.4944394e-06 | 6.5062288e-08 / 0.00017008121 |
| memory_gradients.cognitive.timestep_encoder.mlp.0.weight | 20000 | 0 | 0 | 0.00022254905 | 3.2311925e-06 / 0.0084853424 |
| memory_gradients.cognitive.timestep_encoder.mlp.2.bias | 20000 | 0 | 0 | 3.1162256e-08 | 7.1121464e-10 / 1.8398209e-06 |
| memory_gradients.cognitive.timestep_encoder.mlp.2.weight | 20000 | 0 | 0 | 0.00021304948 | 2.7603276e-06 / 0.010689369 |
| memory_gradients.perceptual.gate_fusion_blocks.proj.bias | 20000 | 0 | 0 | 0.00034889911 | 4.1668092e-05 / 0.025154589 |
| memory_gradients.perceptual.gate_fusion_blocks.proj.weight | 20000 | 0 | 0 | 0.0056102547 | 0.00063913706 / 0.38266727 |
| memory_gradients.perceptual.retrieval_blocks.0.attn_norm.bias | 20000 | 0 | 0 | 0.00069613612 | 7.4821146e-05 / 0.057265159 |
| memory_gradients.perceptual.retrieval_blocks.0.attn_norm.weight | 20000 | 0 | 0 | 0.00071330951 | 7.5359501e-05 / 0.05277697 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn.0.bias | 20000 | 0 | 0 | 0.00024182402 | 2.7146405e-05 / 0.019152313 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn.0.weight | 20000 | 0 | 0 | 0.0039187428 | 0.00041763941 / 0.28780136 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn.2.bias | 20000 | 0 | 0 | 0.00068119764 | 7.4141462e-05 / 0.055656537 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn.2.weight | 20000 | 0 | 0 | 0.0074000318 | 0.00073052431 / 0.55956203 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn_norm.bias | 20000 | 0 | 0 | 0.00068697439 | 7.5125507e-05 / 0.055978965 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn_norm.weight | 20000 | 0 | 0 | 0.00070844778 | 7.6169221e-05 / 0.051059838 |
| memory_gradients.perceptual.retrieval_blocks.0.k_proj.bias | 20000 | 0 | 0 | 8.9352228e-10 | 7.7998698e-11 / 1.6939593e-08 |
| memory_gradients.perceptual.retrieval_blocks.0.k_proj.weight | 20000 | 0 | 0 | 0.00010929529 | 9.9553863e-06 / 0.0018733543 |
| memory_gradients.perceptual.retrieval_blocks.0.q_proj.bias | 20000 | 0 | 0 | 4.0589212e-05 | 3.1787984e-06 / 0.00098464696 |
| memory_gradients.perceptual.retrieval_blocks.0.q_proj.weight | 20000 | 0 | 0 | 9.7376145e-05 | 8.4269814e-06 / 0.0015215888 |
| memory_gradients.perceptual.retrieval_blocks.0.v_proj.bias | 20000 | 0 | 0 | 0.0026449309 | 0.00034446389 / 0.22003663 |
| memory_gradients.perceptual.retrieval_blocks.0.v_proj.weight | 20000 | 0 | 0 | 0.017966019 | 0.0021075457 / 1.424347 |
| memory_gradients.perceptual.retrieval_blocks.1.attn_norm.bias | 20000 | 0 | 0 | 0.00069887781 | 7.6315526e-05 / 0.057673413 |
| memory_gradients.perceptual.retrieval_blocks.1.attn_norm.weight | 20000 | 0 | 0 | 0.00072129455 | 7.7599696e-05 / 0.051991869 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn.0.bias | 20000 | 0 | 0 | 0.00024645782 | 2.6330556e-05 / 0.019956077 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn.0.weight | 20000 | 0 | 0 | 0.0039883106 | 0.00040969541 / 0.30012032 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn.2.bias | 20000 | 0 | 0 | 0.00068701572 | 7.5107113e-05 / 0.056382127 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn.2.weight | 20000 | 0 | 0 | 0.0077343229 | 0.00076207635 / 0.60136288 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn_norm.bias | 20000 | 0 | 0 | 0.00071063443 | 7.9948586e-05 / 0.05753703 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn_norm.weight | 20000 | 0 | 0 | 0.00073147829 | 8.6580367e-05 / 0.05227527 |
| memory_gradients.perceptual.retrieval_blocks.1.k_proj.bias | 20000 | 0 | 0 | 9.1910573e-10 | 1.1958641e-10 / 1.8089555e-08 |
| memory_gradients.perceptual.retrieval_blocks.1.k_proj.weight | 20000 | 0 | 0 | 0.00010596455 | 1.2397473e-05 / 0.0029736045 |
| memory_gradients.perceptual.retrieval_blocks.1.q_proj.bias | 20000 | 0 | 0 | 6.0010211e-06 | 7.3863714e-07 / 0.00018259816 |
| memory_gradients.perceptual.retrieval_blocks.1.q_proj.weight | 20000 | 0 | 0 | 0.00010433571 | 1.3078736e-05 / 0.0028014148 |
| memory_gradients.perceptual.retrieval_blocks.1.v_proj.bias | 20000 | 0 | 0 | 0.00068691027 | 7.5100048e-05 / 0.055967696 |
| memory_gradients.perceptual.retrieval_blocks.1.v_proj.weight | 20000 | 0 | 0 | 0.0046325367 | 0.00041527342 / 0.37851214 |
| memory_gradients.perceptual.timestep_encoder.mlp.0.bias | 20000 | 0 | 0 | 1.3544633e-06 | 8.7174485e-08 / 2.2011925e-05 |
| memory_gradients.perceptual.timestep_encoder.mlp.0.weight | 20000 | 0 | 0 | 2.2553865e-05 | 1.4386121e-06 / 0.00034416071 |
| memory_gradients.perceptual.timestep_encoder.mlp.2.bias | 20000 | 0 | 0 | 8.2034178e-09 | 1.0293412e-09 / 9.130774e-08 |
| memory_gradients.perceptual.timestep_encoder.mlp.2.weight | 20000 | 0 | 0 | 3.3355422e-05 | 2.7473425e-06 / 0.00063811173 |
| memory_gradients.perceptual_encoder.excite.1.bias | 20000 | 0 | 0 | 0.00010965841 | 1.1224521e-05 / 0.0065613384 |
| memory_gradients.perceptual_encoder.excite.1.weight | 20000 | 0 | 0 | 0.00097248853 | 0.00010251412 / 0.051306114 |
| memory_gradients.perceptual_encoder.excite.3.bias | 20000 | 0 | 0 | 0.00024176744 | 2.9374325e-05 / 0.013964268 |
| memory_gradients.perceptual_encoder.excite.3.weight | 20000 | 0 | 0 | 0.00028588696 | 4.0884319e-05 / 0.013017683 |
| memory_gradients.perceptual_encoder.expand.weight | 20000 | 0 | 0 | 0.01817718 | 0.0022349784 / 1.0846506 |
| memory_gradients.perceptual_encoder.reduce.weight | 20000 | 0 | 0 | 0.03273129 | 0.0040190015 / 1.893818 |
| memory_gradients.perceptual_projection.weight | 20000 | 0 | 0 | 0.02323478 | 0.0026439403 / 1.5176181 |
| peak_allocated_gib | 20000 | 0 | 0 | 35.89009 | 27.53414 / 35.89312 |
| seconds | 20000 | 0 | 0 | 4.0731075 | 0.8085444 / 8.0383968 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| 0 | 20000 | 0.01142767 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 20000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000 |

### 闭环评估

- [原始结果](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/621b5f083bdac418/results.json)：结果文件状态 complete，工作台状态 complete；完成 10/10；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000`。
- [原始结果](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/c84432c641387f00/results.json)：结果文件状态 complete，工作台状态 未记录；完成 10/10；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000`。

## V_1_memory_task40_train02 / memory_v1 / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_memory_task40_train02/memory_v1/events/9107c4732b72670d908e-e032dd90b805/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_memory_task40_train02/memory_v1/events/9107c4732b72670d908e-e032dd90b805/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_memory_task40_train02/memory_v1/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task40_train02`；源码：`/nvme3/projects/memory_vla/deployments/V_1_memory_task40_train02`；源码 digest：`b8867b888aad69f408c45d52b10f198543d92801638b4c160287715d654dbd9f`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": null, "experiment_id": null, "training_id": "V_1_memory_task40_train02", "run": "V_1_memory_task40_train02"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task40_train02/config/web_launch.json"}

原始指标：未找到；step 范围 None–None；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 2；原始配置 steps 2。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task40_train02/config/web_launch.json"]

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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。

## b1k2026__v0__v00__train001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train001/baseline/events/8ea9d2497082d41c7ba1-d43b74affa1b/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train001/baseline/events/8ea9d2497082d41c7ba1-d43b74affa1b/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train001/baseline/latest.json)。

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
| b1k2026__v0__v00__train001__step006000 | 56ac5af61a60 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train001__step006000 | 35dd9da32a61 | complete | 2 | 0 | 0 |
| b1k2026__v0__v00__train001__step002000 | 90aaff8721b3 | complete | 10 | 0 | 0 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train002 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train002/baseline/events/10ca1ce2567442c96755-ab706ee6e56a/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train002/baseline/events/10ca1ce2567442c96755-ab706ee6e56a/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train002/baseline/latest.json)。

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
| b1k2026__v0__v00__train002__step006000 | 9b74a2809c8f | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train002__step004000 | 9f7a14a5b521 | complete | 10 | 0 | 0 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train003 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train003/baseline/events/3b88e11c68869709bf28-40cbc4b8baa1/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train003/baseline/events/3b88e11c68869709bf28-40cbc4b8baa1/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train003/baseline/latest.json)。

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

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train004/baseline/events/0dfec4a1572f1412f7d5-4227dd04db8f/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train004/baseline/events/0dfec4a1572f1412f7d5-4227dd04db8f/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train004/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/6650dee7c9ca0511610d960b3ecfb5e59bd2de5825258fdde5844e01322eb177`；源码 digest：`6650dee7c9ca0511610d960b3ecfb5e59bd2de5825258fdde5844e01322eb177`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train004"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–6000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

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
| cuda_peak_bytes | 6000 | 0 | 0 | 4.2348033e+10 | 38527738368 / 42350410752 |
| flow_loss.base | 6000 | 0 | 0 | 0.23738704 | 0.065585349 / 1.3603634 |
| flow_loss.left_arm | 6000 | 0 | 0 | 0.10303785 | 0.014731403 / 1.1217572 |
| flow_loss.left_gripper | 6000 | 0 | 0 | 0.1017653 | 0.011171514 / 1.1851824 |
| flow_loss.right_arm | 6000 | 0 | 0 | 0.10913283 | 0.0167371 / 1.0992135 |
| flow_loss.right_gripper | 6000 | 0 | 0 | 0.19368486 | 0.020924216 / 2.286532 |
| flow_loss.torso | 6000 | 0 | 0 | 0.12862454 | 0.018466678 / 1.1695227 |
| flow_loss.total | 6000 | 0 | 0 | 0.13075236 | 0.026350058 / 1.1422791 |
| global_gradient_norm | 6000 | 0 | 0 | 1.4019389 | 0.15684293 / 4.4650216 |
| gradient_norms.action_head.action_decoder.layer1.W | 6000 | 0 | 0 | 0.34136841 | 0.073539481 / 0.4794375 |
| gradient_norms.action_head.action_encoder.W1.W | 6000 | 0 | 0 | 0.050775367 | 0.0016207262 / 0.15484776 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 6000 | 0 | 0 | 0.02079704 | 0.0060706912 / 0.039901495 |
| gradient_norms.action_head.position_embedding.weight | 6000 | 0 | 0 | 0.0249897 | 0.00056468969 / 0.091104083 |
| gradient_norms.action_head.state_encoder.layer1.W | 6000 | 0 | 0 | 0.026541116 | 6.2670704e-05 / 0.081191972 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 6000 | 0 | 0 | 0.0012456939 | 6.1985193e-05 / 0.0071712853 |
| gradient_norms.action_head.vlln.weight | 6000 | 0 | 0 | 0.0025074254 | 0.00022375101 / 0.0077270339 |
| lr | 6000 | 0 | 0 | 9.7508333e-06 | 3.3333333e-08 / 1e-05 |
| lr_used | 6000 | 1 | 0 | 9.7491667e-06 | 0 / 1e-05 |
| samples_per_second | 6000 | 0 | 0 | 40.57409 | 0.77725157 / 53.374547 |
| step_seconds | 6000 | 0 | 0 | 1.8164065 | 1.1981838 / 82.62937 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 6000 | 0.13075236 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004/step004000/checkpoint |
| 2000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004/step002000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train004__step006000 | aa3048f2f69f | complete | 10 | 0 | 0 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train005 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005/baseline/events/f98945b204c11b10d3e4-84c3f69fdc34/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005/baseline/events/f98945b204c11b10d3e4-84c3f69fdc34/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/fb8f887a26ac79ac463ea6e25f9545e45c216b99c8afd4ea0c9b04a9ed3b4b1b`；源码 digest：`fb8f887a26ac79ac463ea6e25f9545e45c216b99c8afd4ea0c9b04a9ed3b4b1b`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train005"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–6000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 6000 | 0 | 0 | 4.5922772e+10 | 32920820224 / 45924939264 |
| flow_loss.base | 6000 | 0 | 0 | 0.14691119 | 0.041800608 / 1.2171005 |
| flow_loss.left_arm | 6000 | 0 | 0 | 0.043426141 | 0.0043889388 / 1.0452187 |
| flow_loss.left_gripper | 6000 | 0 | 0 | 0.039588632 | 0.003571067 / 1.1386292 |
| flow_loss.right_arm | 6000 | 0 | 0 | 0.048941486 | 0.0063680554 / 1.0582635 |
| flow_loss.right_gripper | 6000 | 0 | 0 | 0.10961364 | 0.0060866014 / 2.1664817 |
| flow_loss.torso | 6000 | 0 | 0 | 0.060202926 | 0.0070021558 / 1.0918462 |
| flow_loss.total | 6000 | 0 | 0 | 0.064231345 | 0.013844822 / 1.0951674 |
| global_gradient_norm | 6000 | 0 | 0 | 0.4095473 | 0.071504645 / 2.5879011 |
| gradient_norms.action_head.action_decoder.layer1.W | 6000 | 0 | 0 | 0.13132249 | 0.031311933 / 0.45347995 |
| gradient_norms.action_head.action_encoder.W1.W | 6000 | 0 | 0 | 0.02908277 | 0.0011441023 / 0.10421495 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 6000 | 0 | 0 | 0.0097206698 | 0.0037769696 / 0.033214837 |
| gradient_norms.action_head.position_embedding.weight | 6000 | 0 | 0 | 0.0059302198 | 0.00030434653 / 0.049563106 |
| gradient_norms.action_head.state_encoder.layer1.W | 6000 | 0 | 0 | 0.017578843 | 4.4890643e-05 / 0.067657784 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 6000 | 0 | 0 | 0.0007729196 | 5.3242708e-05 / 0.0073295352 |
| gradient_norms.action_head.vlln.weight | 6000 | 0 | 0 | 0.0012672194 | 0.00019144165 / 0.010360044 |
| lr | 6000 | 1 | 0 | 5e-05 | 0 / 0.0001 |
| lr_used | 6000 | 1 | 0 | 5e-05 | 0 / 0.0001 |
| samples_per_second | 6000 | 0 | 0 | 27.4361 | 1.0702104 / 32.243368 |
| step_seconds | 6000 | 0 | 0 | 2.3799314 | 1.9849043 / 59.801323 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 6000 | 0.064231345 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/step004000/checkpoint |
| 2000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/step002000/checkpoint |

### 闭环评估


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

## b1k2026__v0__v00__train005__preflight001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight001/baseline/events/68adf9860baac36b48ab-06645cefa056/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight001/baseline/events/68adf9860baac36b48ab-06645cefa056/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight001/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight001`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/a5b88f51cc9baa6b0afb9aa66cebddad7e04efe64fe49bd193ebdd12255eb5c5`；源码 digest：`a5b88f51cc9baa6b0afb9aa66cebddad7e04efe64fe49bd193ebdd12255eb5c5`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train005__preflight001"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–100；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| auto_resume_preflight | True |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | True |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| global_batch_size | 16 |
| gpus | [2] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 16 |
| minimum_free_mib | 70000 |
| notes | V0.0 / N1.7：Stride8单A100吞吐预检，Micro16累积4，Batch64 |
| num_shards_per_epoch | 100000 |
| observation_stride | 8 |
| pause_after_steps | 50 |
| preflight_only | True |
| run_id | b1k2026__v0__v00__train005__preflight001 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| stop_after_steps | 100 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| cuda_peak_bytes | 100 | 0 | 0 | 3.9052755e+10 | 32071163904 / 39126661120 |
| flow_loss.base | 100 | 0 | 0 | 1.1382128 | 0.98482394 / 1.2621996 |
| flow_loss.left_arm | 100 | 0 | 0 | 0.96616222 | 0.69017846 / 1.0494985 |
| flow_loss.left_gripper | 100 | 0 | 0 | 0.97241696 | 0.74048221 / 1.106475 |
| flow_loss.right_arm | 100 | 0 | 0 | 0.96909038 | 0.71951628 / 1.053569 |
| flow_loss.right_gripper | 100 | 0 | 0 | 1.4569158 | 0.8189292 / 2.1680491 |
| flow_loss.torso | 100 | 0 | 0 | 1.0045649 | 0.87846947 / 1.1019515 |
| flow_loss.total | 100 | 0 | 0 | 1.0177826 | 0.79128091 / 1.1135154 |
| global_gradient_norm | 100 | 0 | 0 | 0.43288639 | 0.089039803 / 1.5977937 |
| gradient_norms.action_head.action_decoder.layer1.W | 100 | 0 | 0 | 0.14513167 | 0.046559568 / 0.35564867 |
| gradient_norms.action_head.action_encoder.W1.W | 100 | 0 | 0 | 0.020395812 | 0.0012475868 / 0.086145937 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 100 | 0 | 0 | 0.0092061773 | 0.0041280151 / 0.021207934 |
| gradient_norms.action_head.position_embedding.weight | 100 | 0 | 0 | 0.0089762518 | 0.00034819025 / 0.04319413 |
| gradient_norms.action_head.state_encoder.layer1.W | 100 | 0 | 0 | 0.0017823119 | 8.1134909e-05 / 0.010281638 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 100 | 0 | 0 | 0.0010160123 | 7.9605044e-05 / 0.0062668482 |
| gradient_norms.action_head.vlln.weight | 100 | 0 | 0 | 0.0020757446 | 0.00018612163 / 0.012090654 |
| lr | 100 | 0 | 0 | 1.6833333e-05 | 3.3333333e-07 / 3.3333333e-05 |
| lr_used | 100 | 1 | 0 | 1.65e-05 | 0 / 3.3e-05 |
| samples_per_second | 100 | 0 | 0 | 29.935153 | 0.64639487 / 35.368905 |
| step_seconds | 100 | 0 | 0 | 5.713081 | 1.809499 / 99.010687 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 100 | 1.0177826 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 100 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight001/step000100/checkpoint |
| 50 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight001/step000050/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train005__preflight002 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight002/baseline/events/5a4b874fd2d81c9bf44b-338891b386cf/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight002/baseline/events/5a4b874fd2d81c9bf44b-338891b386cf/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight002/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight002`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/fefaf90b1d2e6d971e74dedee301b9a1687c7b0dce57424896cbc60f03a1de01`；源码 digest：`fefaf90b1d2e6d971e74dedee301b9a1687c7b0dce57424896cbc60f03a1de01`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train005__preflight002"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–100；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| auto_resume_preflight | True |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | True |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 32, "gradient_accumulation_steps": 2, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| global_batch_size | 32 |
| gpus | [2] |
| gradient_accumulation_steps | 2 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 32 |
| minimum_free_mib | 70000 |
| notes | V0.0 / N1.7：Stride8单A100吞吐预检，Micro32累积2，Batch64 |
| num_shards_per_epoch | 100000 |
| observation_stride | 8 |
| pause_after_steps | 50 |
| preflight_only | True |
| run_id | b1k2026__v0__v00__train005__preflight002 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| stop_after_steps | 100 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| cuda_peak_bytes | 100 | 0 | 0 | 4.3390767e+10 | 32060677120 / 43513802752 |
| flow_loss.base | 100 | 0 | 0 | 1.1292306 | 1.0072052 / 1.2138128 |
| flow_loss.left_arm | 100 | 0 | 0 | 0.96298942 | 0.68409198 / 1.0479492 |
| flow_loss.left_gripper | 100 | 0 | 0 | 0.97364561 | 0.76388717 / 1.0940533 |
| flow_loss.right_arm | 100 | 0 | 0 | 0.97636877 | 0.72806726 / 1.055599 |
| flow_loss.right_gripper | 100 | 0 | 0 | 1.4436224 | 0.76863992 / 2.1250076 |
| flow_loss.torso | 100 | 0 | 0 | 1.0104436 | 0.85114461 / 1.0742321 |
| flow_loss.total | 100 | 0 | 0 | 1.0183583 | 0.78139695 / 1.0917491 |
| global_gradient_norm | 100 | 0 | 0 | 0.39280045 | 0.081140898 / 1.5328525 |
| gradient_norms.action_head.action_decoder.layer1.W | 100 | 0 | 0 | 0.13904563 | 0.044093005 / 0.34537858 |
| gradient_norms.action_head.action_encoder.W1.W | 100 | 0 | 0 | 0.019934443 | 0.001178715 / 0.088185295 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 100 | 0 | 0 | 0.0089863615 | 0.0044574384 / 0.023304893 |
| gradient_norms.action_head.position_embedding.weight | 100 | 0 | 0 | 0.0084929924 | 0.00034594774 / 0.044494845 |
| gradient_norms.action_head.state_encoder.layer1.W | 100 | 0 | 0 | 0.0018218917 | 6.4205284e-05 / 0.012335652 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 100 | 0 | 0 | 0.00097051719 | 6.6338929e-05 / 0.0045789233 |
| gradient_norms.action_head.vlln.weight | 100 | 0 | 0 | 0.0020188904 | 0.00019429879 / 0.010566499 |
| lr | 100 | 0 | 0 | 1.6833333e-05 | 3.3333333e-07 / 3.3333333e-05 |
| lr_used | 100 | 1 | 0 | 1.65e-05 | 0 / 3.3e-05 |
| samples_per_second | 100 | 0 | 0 | 32.80824 | 0.67275433 / 38.045887 |
| step_seconds | 100 | 0 | 0 | 5.5543684 | 1.6821792 / 95.131309 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 100 | 1.0183583 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 100 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight002/step000100/checkpoint |
| 50 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight002/step000050/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train005__preflight003 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight003/baseline/events/7c03be0bda6a1dad162d-6d6d10a32a07/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight003/baseline/events/7c03be0bda6a1dad162d-6d6d10a32a07/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight003/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight003`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1`；源码 digest：`62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train005__preflight003"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–100；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| auto_resume_preflight | True |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | True |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 64, "gradient_accumulation_steps": 1, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| global_batch_size | 64 |
| gpus | [2] |
| gradient_accumulation_steps | 1 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 64 |
| minimum_free_mib | 70000 |
| notes | V0.0 / N1.7：Stride8单A100吞吐预检，Micro64累积1，Batch64 |
| num_shards_per_epoch | 100000 |
| observation_stride | 8 |
| pause_after_steps | 50 |
| preflight_only | True |
| run_id | b1k2026__v0__v00__train005__preflight003 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| stop_after_steps | 100 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| cuda_peak_bytes | 100 | 0 | 0 | 4.5772533e+10 | 32920820224 / 45919991296 |
| flow_loss.base | 100 | 0 | 0 | 1.1366719 | 1.011141 / 1.2171033 |
| flow_loss.left_arm | 100 | 0 | 0 | 0.96547866 | 0.70949895 / 1.0452128 |
| flow_loss.left_gripper | 100 | 0 | 0 | 0.97418844 | 0.79232675 / 1.1383245 |
| flow_loss.right_arm | 100 | 0 | 0 | 0.97416908 | 0.71970245 / 1.058138 |
| flow_loss.right_gripper | 100 | 0 | 0 | 1.4524583 | 0.74059069 / 2.1664906 |
| flow_loss.torso | 100 | 0 | 0 | 1.0108521 | 0.86799055 / 1.0915778 |
| flow_loss.total | 100 | 0 | 0 | 1.0198959 | 0.79903578 / 1.095161 |
| global_gradient_norm | 100 | 0 | 0 | 0.38845165 | 0.071410842 / 1.5831494 |
| gradient_norms.action_head.action_decoder.layer1.W | 100 | 0 | 0 | 0.13686274 | 0.039234523 / 0.30809772 |
| gradient_norms.action_head.action_encoder.W1.W | 100 | 0 | 0 | 0.019955773 | 0.0011560956 / 0.093047515 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 100 | 0 | 0 | 0.0091039795 | 0.0041194018 / 0.020105436 |
| gradient_norms.action_head.position_embedding.weight | 100 | 0 | 0 | 0.0085275067 | 0.00030917555 / 0.043620333 |
| gradient_norms.action_head.state_encoder.layer1.W | 100 | 0 | 0 | 0.0022158114 | 4.498626e-05 / 0.012361094 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 100 | 0 | 0 | 0.0011292905 | 5.7096007e-05 / 0.0069798385 |
| gradient_norms.action_head.vlln.weight | 100 | 0 | 0 | 0.0023403223 | 0.00019699629 / 0.01883884 |
| lr | 100 | 0 | 0 | 1.6833333e-05 | 3.3333333e-07 / 3.3333333e-05 |
| lr_used | 100 | 1 | 0 | 1.65e-05 | 0 / 3.3e-05 |
| samples_per_second | 100 | 0 | 0 | 34.322562 | 0.66688855 / 39.782372 |
| step_seconds | 100 | 0 | 0 | 5.3208438 | 1.6087527 / 95.968059 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 100 | 1.0198959 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 100 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight003/step000100/checkpoint |
| 50 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight003/step000050/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train005__preflight004 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight004/baseline/events/9ba74a2de134e9c3f662-e951b2dbbeca/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight004/baseline/events/9ba74a2de134e9c3f662-e951b2dbbeca/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight004/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight004`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1`；源码 digest：`62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train005__preflight004"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–60；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| auto_resume_preflight | True |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | True |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 64, "gradient_accumulation_steps": 1, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| global_batch_size | 64 |
| gpus | [2] |
| gradient_accumulation_steps | 1 |
| gradient_checkpointing | False |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 64 |
| minimum_free_mib | 70000 |
| notes | V0.0 / N1.7：Stride8单A100吞吐预检，Micro64关闭重算，Batch64 |
| num_shards_per_epoch | 100000 |
| observation_stride | 8 |
| pause_after_steps | 50 |
| preflight_only | True |
| run_id | b1k2026__v0__v00__train005__preflight004 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| stop_after_steps | 60 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| cuda_peak_bytes | 60 | 0 | 0 | 4.5697516e+10 | 32920820224 / 45919991296 |
| flow_loss.base | 60 | 0 | 0 | 1.1523632 | 1.0519619 / 1.2171124 |
| flow_loss.left_arm | 60 | 0 | 0 | 1.0081285 | 0.96874401 / 1.0452175 |
| flow_loss.left_gripper | 60 | 0 | 0 | 0.99826446 | 0.89798939 / 1.1382256 |
| flow_loss.right_arm | 60 | 0 | 0 | 1.0089783 | 0.9734572 / 1.0581611 |
| flow_loss.right_gripper | 60 | 0 | 0 | 1.7313528 | 1.0589676 / 2.1664691 |
| flow_loss.torso | 60 | 0 | 0 | 1.0372372 | 0.9824518 / 1.0916955 |
| flow_loss.total | 60 | 0 | 0 | 1.0632784 | 1.0180891 / 1.0951594 |
| global_gradient_norm | 60 | 0 | 0 | 0.19368008 | 0.071557708 / 0.33278748 |
| gradient_norms.action_head.action_decoder.layer1.W | 60 | 0 | 0 | 0.1031457 | 0.039352629 / 0.19628052 |
| gradient_norms.action_head.action_encoder.W1.W | 60 | 0 | 0 | 0.0021167417 | 0.0011544696 / 0.0039522839 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 60 | 0 | 0 | 0.007143685 | 0.0043436536 / 0.011024484 |
| gradient_norms.action_head.position_embedding.weight | 60 | 0 | 0 | 0.00065297268 | 0.00030913184 / 0.0015327351 |
| gradient_norms.action_head.state_encoder.layer1.W | 60 | 0 | 0 | 0.00072212735 | 4.5150016e-05 / 0.0079493187 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 60 | 0 | 0 | 0.00037615014 | 6.1482402e-05 / 0.0018820479 |
| gradient_norms.action_head.vlln.weight | 60 | 0 | 0 | 0.00068874457 | 0.00019783697 / 0.0037408173 |
| lr | 60 | 0 | 0 | 1.0166667e-05 | 3.3333333e-07 / 2e-05 |
| lr_used | 60 | 1 | 0 | 9.8333333e-06 | 0 / 1.9666667e-05 |
| samples_per_second | 60 | 0 | 0 | 34.285693 | 0.63175898 / 39.192859 |
| step_seconds | 60 | 0 | 0 | 6.5608441 | 1.6329505 / 101.30446 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 60 | 1.0632784 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 60 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight004/step000060/checkpoint |
| 50 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight004/step000050/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train005__preflight005 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight005/baseline/events/04b00211f54494f9243a-9f2cf981f89c/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight005/baseline/events/04b00211f54494f9243a-9f2cf981f89c/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight005/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight005`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1`；源码 digest：`62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train005__preflight005"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–60；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| auto_resume_preflight | True |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | True |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 32, "gradient_accumulation_steps": 2, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| global_batch_size | 32 |
| gpus | [2, 3] |
| gradient_accumulation_steps | 2 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 16 |
| minimum_free_mib | 79000 |
| notes | V0.0 / N1.7：Stride8双A100吞吐预检，Micro16累积2，Batch64 |
| num_shards_per_epoch | 100000 |
| observation_stride | 8 |
| pause_after_steps | 50 |
| preflight_only | True |
| run_id | b1k2026__v0__v00__train005__preflight005 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| stop_after_steps | 60 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| cuda_peak_bytes | 60 | 0 | 0 | 4.5481031e+10 | 38534225408 / 45609005568 |
| flow_loss.base | 60 | 0 | 0 | 1.1546725 | 1.0367076 / 1.2657364 |
| flow_loss.left_arm | 60 | 0 | 0 | 1.0129012 | 0.9611485 / 1.0647811 |
| flow_loss.left_gripper | 60 | 0 | 0 | 1.0126942 | 0.89206636 / 1.1512956 |
| flow_loss.right_arm | 60 | 0 | 0 | 1.0128468 | 0.97050507 / 1.0719475 |
| flow_loss.right_gripper | 60 | 0 | 0 | 1.7088233 | 1.228658 / 2.1309065 |
| flow_loss.torso | 60 | 0 | 0 | 1.0298465 | 0.95380232 / 1.1082721 |
| flow_loss.total | 60 | 0 | 0 | 1.064572 | 1.020737 / 1.1188149 |
| global_gradient_norm | 60 | 0 | 0 | 0.21622749 | 0.12278843 / 0.32501566 |
| gradient_norms.action_head.action_decoder.layer1.W | 60 | 0 | 0 | 0.11329571 | 0.062486611 / 0.19069621 |
| gradient_norms.action_head.action_encoder.W1.W | 60 | 0 | 0 | 0.0027800226 | 0.0014718259 / 0.0053085517 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 60 | 0 | 0 | 0.0082650661 | 0.005526362 / 0.019395778 |
| gradient_norms.action_head.position_embedding.weight | 60 | 0 | 0 | 0.00093465372 | 0.00050176051 / 0.0018093258 |
| gradient_norms.action_head.state_encoder.layer1.W | 60 | 0 | 0 | 0.0008056652 | 6.7146051e-05 / 0.0053835884 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 60 | 0 | 0 | 0.00039989255 | 7.1474955e-05 / 0.00097646343 |
| gradient_norms.action_head.vlln.weight | 60 | 0 | 0 | 0.00078490915 | 0.00021316847 / 0.0019479838 |
| lr | 60 | 0 | 0 | 1.0166667e-05 | 3.3333333e-07 / 2e-05 |
| lr_used | 60 | 1 | 0 | 9.8333333e-06 | 0 / 1.9666667e-05 |
| samples_per_second | 60 | 0 | 0 | 49.337486 | 0.64115484 / 54.817389 |
| step_seconds | 60 | 0 | 0 | 4.728438 | 1.165267 / 99.658092 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 60 | 1.064572 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 60 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight005/step000060/checkpoint |
| 50 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight005/step000050/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train005__preflight006 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight006/baseline/events/48d8ba214bd99181d0e8-863a8af32d7e/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight006/baseline/events/48d8ba214bd99181d0e8-863a8af32d7e/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight006/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight006`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1`；源码 digest：`62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train005__preflight006"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–60；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| auto_resume_preflight | True |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | True |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 64, "gradient_accumulation_steps": 1, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| global_batch_size | 64 |
| gpus | [2, 3] |
| gradient_accumulation_steps | 1 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 32 |
| minimum_free_mib | 79000 |
| notes | V0.0 / N1.7：Stride8双A100吞吐预检，Micro32累积1，Batch64 |
| num_shards_per_epoch | 100000 |
| observation_stride | 8 |
| pause_after_steps | 50 |
| preflight_only | True |
| run_id | b1k2026__v0__v00__train005__preflight006 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| stop_after_steps | 60 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| cuda_peak_bytes | 60 | 0 | 0 | 4.3439123e+10 | 38534224896 / 43533518336 |
| flow_loss.base | 60 | 0 | 0 | 1.1434413 | 1.0378741 / 1.277164 |
| flow_loss.left_arm | 60 | 0 | 0 | 1.0039912 | 0.9595185 / 1.047885 |
| flow_loss.left_gripper | 60 | 0 | 0 | 1.0014057 | 0.8917712 / 1.1250378 |
| flow_loss.right_arm | 60 | 0 | 0 | 1.0148705 | 0.96200313 / 1.077125 |
| flow_loss.right_gripper | 60 | 0 | 0 | 1.7021176 | 1.0763821 / 2.2567613 |
| flow_loss.torso | 60 | 0 | 0 | 1.033069 | 0.96829361 / 1.1166099 |
| flow_loss.total | 60 | 0 | 0 | 1.0607894 | 1.0157673 / 1.1039655 |
| global_gradient_norm | 60 | 0 | 0 | 0.20165669 | 0.10539799 / 0.31552675 |
| gradient_norms.action_head.action_decoder.layer1.W | 60 | 0 | 0 | 0.10750225 | 0.056687329 / 0.18424587 |
| gradient_norms.action_head.action_encoder.W1.W | 60 | 0 | 0 | 0.0023623464 | 0.0013754724 / 0.0044736844 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 60 | 0 | 0 | 0.0081111765 | 0.005402131 / 0.013126968 |
| gradient_norms.action_head.position_embedding.weight | 60 | 0 | 0 | 0.00079271736 | 0.00044823939 / 0.0017929629 |
| gradient_norms.action_head.state_encoder.layer1.W | 60 | 0 | 0 | 0.00057835939 | 5.2488514e-05 / 0.0026557369 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 60 | 0 | 0 | 0.00037370111 | 8.5170272e-05 / 0.0015430807 |
| gradient_norms.action_head.vlln.weight | 60 | 0 | 0 | 0.00069633403 | 0.00018439764 / 0.0031917128 |
| lr | 60 | 0 | 0 | 1.0166667e-05 | 3.3333333e-07 / 2e-05 |
| lr_used | 60 | 1 | 0 | 9.8333333e-06 | 0 / 1.9666667e-05 |
| samples_per_second | 60 | 0 | 0 | 50.198844 | 0.62726344 / 56.022745 |
| step_seconds | 60 | 0 | 0 | 4.791397 | 1.14679 / 101.29849 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 60 | 1.0607894 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 60 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight006/step000060/checkpoint |
| 50 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight006/step000050/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train006 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train006/baseline/events/74db6207400ee7608d22-fbe2a7d8f7ac/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train006/baseline/events/74db6207400ee7608d22-fbe2a7d8f7ac/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train006/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/ec670389ba9a555606d13409ce18884b5125b92d0f3d5bf7a051cef4962214d0`；源码 digest：`ec670389ba9a555606d13409ce18884b5125b92d0f3d5bf7a051cef4962214d0`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train006"}

初始权重 / 恢复：{"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 14000, "batch": {"accumulation": 8, "effective": 32, "microbatch": 4, "world_size": 1}, "checkpoint_policy": {"mode": "steps", "steps": [10000, 15000, 20000]}, "dataset_cursor": "retain", "gpus": [2], "learning_rate": 1e-05, "notes": "追加训练 6000→20000", "optimizer": "retain", "parent_batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step006000/checkpoint", "parent_checkpoint_sha256": "5ca64f6b52a5a7a47d53ca19419beb893a9f470280c78e5f45a3a67d2aa6f4e6", "parent_gpus": [1], "parent_job_sha256": "90036ed50659f445ad80ac5ef64cfda6d726fb9262c62c1d957a4c450d422525", "parent_recipe_sha256": "52f069646885d9f6f49cdc92351ed487fec716471429819b561c29324f70bb6d", "parent_step": 6000, "rng": "retain", "scheduler": "constant", "scheduler_policy": "explicit-new-phase", "storage": "in-place-v1", "training_state_sha256": {"dataset_state.json": "67d801cae6299c082def4ff2f5cba87c466f3ed11a37ebbc75be065de93727c4", "optimizer.pt": "b2244e29c4d51a7103712e8e2fb065e486e128ef5a247d03653fbfdfd38dbb1b", "rng_state.pth": "1598ff24ce8feb78b126f1de447e6f07717253c68e1b069dfd7616cc9b39410b", "scheduler.pt": "2c960d31406b345d9ea0d680e904d6145dbe0fc3b960fbf26ae378848e83ec25", "trainer_state.json": "4d91ce9f95ee8465e6d0837b315ac69bb1ba787fee60e0457af319d461799463"}, "warmup_ratio": 0}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step006000/checkpoint", "sha256": "5ca64f6b52a5a7a47d53ca19419beb893a9f470280c78e5f45a3a67d2aa6f4e6"}

原始指标：已归档；step 范围 1–12000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 20000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 32 |
| engineering_only | False |
| enqueue | False |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 4, "gradient_accumulation_steps": 8, "learning_rate": 1e-05, "max_steps": 20000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 6 |
| global_batch_size | 4 |
| gpus | [2] |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 20000 |
| microbatch | 4 |
| minimum_free_mib | 44000 |
| notes | V0.0 / N1.7：仅训练开门阶段，验证精准操作能否独立学会 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train006 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| stage_selection | {"execution": "continuous", "language": "task", "registry_sha256": "ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0", "stage_ids": ["task040_8f4e844fcf43"]} |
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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 12000 | 0 | 0 | 3.6399561e+10 | 32050391040 / 36937095680 |
| flow_loss.base | 12000 | 0 | 0 | 0.092815474 | 0.024904942 / 1.1328223 |
| flow_loss.left_arm | 12000 | 0 | 0 | 0.02221547 | 0.0021052925 / 1.0459154 |
| flow_loss.left_gripper | 12000 | 0 | 0 | 0.022016712 | 0.0016614798 / 1.0870788 |
| flow_loss.right_arm | 12000 | 0 | 0 | 0.03146208 | 0.0038337936 / 1.0668844 |
| flow_loss.right_gripper | 12000 | 0 | 0 | 0.10332025 | 0.0030723272 / 2.2154093 |
| flow_loss.torso | 12000 | 0 | 0 | 0.030625875 | 0.0031162591 / 1.0941697 |
| flow_loss.total | 12000 | 0 | 0 | 0.039218684 | 0.0090778366 / 1.0968852 |
| global_gradient_norm | 12000 | 0 | 0 | 0.37506704 | 0.093799084 / 2.1557543 |
| gradient_norms.action_head.action_decoder.layer1.W | 12000 | 0 | 0 | 0.11970159 | 0.026671063 / 0.46098015 |
| gradient_norms.action_head.action_encoder.W1.W | 12000 | 0 | 0 | 0.029396205 | 0.001264515 / 0.1298032 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 12000 | 0 | 0 | 0.009420176 | 0.0029646168 / 0.046605617 |
| gradient_norms.action_head.position_embedding.weight | 12000 | 0 | 0 | 0.0045018665 | 0.00041393566 / 0.052803803 |
| gradient_norms.action_head.state_encoder.layer1.W | 12000 | 0 | 0 | 0.019931377 | 4.3506243e-05 / 0.2462776 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 12000 | 0 | 0 | 0.00081431092 | 5.0911967e-05 / 0.0084665678 |
| gradient_norms.action_head.vlln.weight | 12000 | 0 | 0 | 0.0013418159 | 0.00020521865 / 0.0093655353 |
| lr | 12000 | 1 | 0 | 3e-05 | 0 / 0.0001 |
| lr_used | 12000 | 1 | 0 | 3e-05 | 0 / 0.0001 |
| samples_per_second | 12000 | 0 | 0 | 21.301055 | 0.22777723 / 28.10607 |
| step_seconds | 12000 | 0 | 0 | 2.5265244 | 1.4518647 / 140.48815 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 12000 | 0.039218684 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step012000/checkpoint |
| 10000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step010000/checkpoint |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step004000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train006__step006000 | 52439c7ad5af | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train006__step012000 | eaebd419d542 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |

作业 52439c7ad5af，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 eaebd419d542，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train006__correction001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train006__correction001/baseline/events/880915108f94f239d426-eefd1feaddec/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train006__correction001/baseline/events/880915108f94f239d426-eefd1feaddec/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train006__correction001/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/continuations/correction001`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/c244129f5d530d4304ac7959110c7c91185790968c44c2f9f53570767f0cfba7`；源码 digest：`c244129f5d530d4304ac7959110c7c91185790968c44c2f9f53570767f0cfba7`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train006__correction001"}

初始权重 / 恢复：{"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 6000, "batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "checkpoint_policy": {"mode": "steps", "steps": [9000, 12000]}, "correction_id": "correction001", "dataset_cursor": "retain", "gpus": [2], "learning_rate": 1e-05, "notes": "V0.0 开门专项从原6k纠正续训至12k，恒定低学习率Batch64", "optimizer": "retain", "parent_batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step006000/checkpoint", "parent_checkpoint_sha256": "5ca64f6b52a5a7a47d53ca19419beb893a9f470280c78e5f45a3a67d2aa6f4e6", "parent_gpus": [1], "parent_job_path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/job-before-step006000.json", "parent_job_sha256": "90036ed50659f445ad80ac5ef64cfda6d726fb9262c62c1d957a4c450d422525", "parent_recipe_sha256": "52f069646885d9f6f49cdc92351ed487fec716471429819b561c29324f70bb6d", "parent_step": 6000, "rng": "retain", "scheduler": "constant", "scheduler_policy": "explicit-new-phase", "storage": "correction-v1", "training_state_sha256": {"dataset_state.json": "67d801cae6299c082def4ff2f5cba87c466f3ed11a37ebbc75be065de93727c4", "optimizer.pt": "b2244e29c4d51a7103712e8e2fb065e486e128ef5a247d03653fbfdfd38dbb1b", "rng_state.pth": "1598ff24ce8feb78b126f1de447e6f07717253c68e1b069dfd7616cc9b39410b", "scheduler.pt": "2c960d31406b345d9ea0d680e904d6145dbe0fc3b960fbf26ae378848e83ec25", "trainer_state.json": "4d91ce9f95ee8465e6d0837b315ac69bb1ba787fee60e0457af319d461799463"}, "warmup_ratio": 0}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step006000/checkpoint", "sha256": "5ca64f6b52a5a7a47d53ca19419beb893a9f470280c78e5f45a3a67d2aa6f4e6"}

原始指标：已归档；step 范围 6001–12000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 12000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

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
| formal_training_number | 6 |
| global_batch_size | 8 |
| gpus | [2] |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 12000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.0 / N1.7：仅训练开门阶段，验证精准操作能否独立学会 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train006 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| stage_selection | {"execution": "continuous", "language": "task", "registry_sha256": "ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0", "stage_ids": ["task040_8f4e844fcf43"]} |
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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 6000 | 0 | 0 | 3.692153e+10 | 36921530368 / 36921530368 |
| flow_loss.base | 6000 | 0 | 0 | 0.061223317 | 0.026814985 / 0.13557673 |
| flow_loss.left_arm | 6000 | 0 | 0 | 0.0050833279 | 0.001774246 / 0.034745663 |
| flow_loss.left_gripper | 6000 | 0 | 0 | 0.0045285809 | 0.0014801474 / 0.0343934 |
| flow_loss.right_arm | 6000 | 0 | 0 | 0.012702042 | 0.0044050525 / 0.044982386 |
| flow_loss.right_gripper | 6000 | 0 | 0 | 0.060717333 | 0.0049243714 / 0.27705303 |
| flow_loss.torso | 6000 | 0 | 0 | 0.0097881867 | 0.0031322362 / 0.056243371 |
| flow_loss.total | 6000 | 0 | 0 | 0.017937661 | 0.0093352691 / 0.053555955 |
| global_gradient_norm | 6000 | 0 | 0 | 0.28237815 | 0.14458884 / 0.48899719 |
| gradient_norms.action_head.action_decoder.layer1.W | 6000 | 0 | 0 | 0.090127763 | 0.045613717 / 0.15980664 |
| gradient_norms.action_head.action_encoder.W1.W | 6000 | 0 | 0 | 0.021435531 | 0.0097833527 / 0.054392975 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 6000 | 0 | 0 | 0.0072810901 | 0.0032321517 / 0.028800678 |
| gradient_norms.action_head.position_embedding.weight | 6000 | 0 | 0 | 0.002288361 | 0.00039001871 / 0.026104357 |
| gradient_norms.action_head.state_encoder.layer1.W | 6000 | 0 | 0 | 0.018197084 | 0.0037838784 / 0.11234532 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 6000 | 0 | 0 | 0.00064661446 | 6.5115892e-05 / 0.0056143706 |
| gradient_norms.action_head.vlln.weight | 6000 | 0 | 0 | 0.0011282866 | 0.00043812825 / 0.0069429236 |
| lr | 6000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| lr_used | 6000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| samples_per_second | 6000 | 0 | 0 | 26.375362 | 0.46267837 / 30.837569 |
| step_seconds | 6000 | 0 | 0 | 3.2558364 | 2.0753906 / 138.32503 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 6000 | 0.017937661 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/continuations/correction001/step012000/checkpoint |
| 9000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/continuations/correction001/step009000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train006__preflight001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train006__preflight001/baseline/events/23e3d5ece085828967b4-42451491b16c/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train006__preflight001/baseline/events/23e3d5ece085828967b4-42451491b16c/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train006__preflight001/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/preflight001`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/ebd0cde0a4affb7afd49395d1c7ae40baba0e01520c67f689d038be7c78651ee`；源码 digest：`ebd0cde0a4affb7afd49395d1c7ae40baba0e01520c67f689d038be7c78651ee`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train006__preflight001"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–80；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| auto_resume_preflight | True |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| data_prefetch_shards | 2 |
| data_preparation_workers | 2 |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | True |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 64, "gradient_accumulation_steps": 1, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| global_batch_size | 64 |
| gpus | [2] |
| gradient_accumulation_steps | 1 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 64 |
| minimum_free_mib | 70000 |
| notes | V0.0 / N1.7：独立数据流水线预检，双CPU准备进程，单A100 Batch64 |
| num_shards_per_epoch | 100000 |
| observation_stride | 8 |
| pause_after_steps | 50 |
| preflight_only | True |
| run_id | b1k2026__v0__v00__train006__preflight001 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| stop_after_steps | 80 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| video_decode_threads | 1 |
| warmup_ratio | 0.05 |
| weight_decay | 1e-05 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 80 | 0 | 0 | 4.5744402e+10 | 32920820224 / 45919991296 |
| flow_loss.base | 80 | 0 | 0 | 1.1517164 | 1.0527414 / 1.2171055 |
| flow_loss.left_arm | 80 | 0 | 0 | 1.0026597 | 0.93819843 / 1.045222 |
| flow_loss.left_gripper | 80 | 0 | 0 | 0.99947837 | 0.89809024 / 1.1387856 |
| flow_loss.right_arm | 80 | 0 | 0 | 1.0050835 | 0.9487821 / 1.058319 |
| flow_loss.right_gripper | 80 | 0 | 0 | 1.5690089 | 0.94593096 / 2.1664486 |
| flow_loss.torso | 80 | 0 | 0 | 1.0308194 | 0.95447373 / 1.0918968 |
| flow_loss.total | 80 | 0 | 0 | 1.0522225 | 0.97145412 / 1.0951647 |
| global_gradient_norm | 80 | 0 | 0 | 0.24193359 | 0.071648747 / 0.95664811 |
| gradient_norms.action_head.action_decoder.layer1.W | 80 | 0 | 0 | 0.10790167 | 0.039360993 / 0.22879437 |
| gradient_norms.action_head.action_encoder.W1.W | 80 | 0 | 0 | 0.0065521292 | 0.0011615201 / 0.05579301 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 80 | 0 | 0 | 0.0074450468 | 0.0043085958 / 0.016109603 |
| gradient_norms.action_head.position_embedding.weight | 80 | 0 | 0 | 0.0023815576 | 0.00030982131 / 0.026316637 |
| gradient_norms.action_head.state_encoder.layer1.W | 80 | 0 | 0 | 0.00099166881 | 4.4755277e-05 / 0.0076752086 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 80 | 0 | 0 | 0.00058479701 | 5.6369852e-05 / 0.0048424602 |
| gradient_norms.action_head.vlln.weight | 80 | 0 | 0 | 0.0012374132 | 0.00019577671 / 0.012289573 |
| lr | 80 | 0 | 0 | 1.35e-05 | 3.3333333e-07 / 2.6666667e-05 |
| lr_used | 80 | 1 | 0 | 1.3166667e-05 | 0 / 2.6333333e-05 |
| samples_per_second | 80 | 0 | 0 | 36.649479 | 0.95489826 / 41.355743 |
| step_seconds | 80 | 0 | 0 | 3.2375102 | 1.5475481 / 67.022847 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 80 | 1.0522225 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 80 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/preflight001/step000080/checkpoint |
| 50 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/preflight001/step000050/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train007 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train007/baseline/events/9a06203ce42ac4470ec4-c16a90938f4d/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train007/baseline/events/9a06203ce42ac4470ec4-c16a90938f4d/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train007/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/c7dab3a2bfe2281eb9de5615c0a32ce226d99cc8fa7ef9e04d60e7f301d11f79`；源码 digest：`c7dab3a2bfe2281eb9de5615c0a32ce226d99cc8fa7ef9e04d60e7f301d11f79`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train007"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–12000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 12000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train007__preflight002 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| depends_on | ["b1k2026__v0__v00__train004"] |
| effective_batch | 64 |
| engineering_only | False |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 7 |
| global_batch_size | 16 |
| gpus | [0, 2] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | Task40末技能专项操作能力对照 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train007 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| stage_selection | {"execution": "continuous", "language": "task", "registry_sha256": "ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0", "stage_ids": ["task040_b57d225aa65a"]} |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| cuda_peak_bytes | 12000 | 0 | 0 | 4.3420233e+10 | 38529999360 / 43423256064 |
| flow_loss.base | 12000 | 0 | 0 | 0.076009055 | 0.019286477 / 1.1740276 |
| flow_loss.left_arm | 12000 | 0 | 0 | 0.025083706 | 0.0018053485 / 1.069205 |
| flow_loss.left_gripper | 12000 | 0 | 0 | 0.0235715 | 0.0015116881 / 1.1647577 |
| flow_loss.right_arm | 12000 | 0 | 0 | 0.034436906 | 0.0044188803 / 1.1201059 |
| flow_loss.right_gripper | 12000 | 0 | 0 | 0.10731795 | 0.0049921281 / 2.165647 |
| flow_loss.torso | 12000 | 0 | 0 | 0.030192504 | 0.002662939 / 1.0727479 |
| flow_loss.total | 12000 | 0 | 0 | 0.03897091 | 0.0070349973 / 1.1178756 |
| global_gradient_norm | 12000 | 0 | 0 | 0.34135334 | 0.086624034 / 2.3564906 |
| gradient_norms.action_head.action_decoder.layer1.W | 12000 | 0 | 0 | 0.10400456 | 0.026378326 / 0.44794613 |
| gradient_norms.action_head.action_encoder.W1.W | 12000 | 0 | 0 | 0.025991795 | 0.0014118713 / 0.11957184 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 12000 | 0 | 0 | 0.0086525251 | 0.0031603866 / 0.038798138 |
| gradient_norms.action_head.position_embedding.weight | 12000 | 0 | 0 | 0.0042432257 | 0.00032661358 / 0.054109726 |
| gradient_norms.action_head.state_encoder.layer1.W | 12000 | 0 | 0 | 0.012771187 | 7.4450065e-05 / 0.18156224 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 12000 | 0 | 0 | 0.00071168782 | 5.2754396e-05 / 0.0087091895 |
| gradient_norms.action_head.vlln.weight | 12000 | 0 | 0 | 0.0013066417 | 0.00019522419 / 0.0085482355 |
| lr | 12000 | 1 | 0 | 3e-05 | 0 / 0.0001 |
| lr_used | 12000 | 1 | 0 | 3e-05 | 0 / 0.0001 |
| samples_per_second | 12000 | 0 | 0 | 33.66148 | 0.68483582 / 48.926337 |
| step_seconds | 12000 | 0 | 0 | 2.2237484 | 1.3077521 / 93.46109 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 12000 | 0.03897091 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step012000/checkpoint |
| 9000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step009000/checkpoint |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step004000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train007__step006000 | 571fe58ece30 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train007__step012000 | 3b7369b388c5 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train007__step012000 | 3b7369b388c5 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train007__step004000 | c6dc097b96ff | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |

作业 571fe58ece30，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 3b7369b388c5，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 3b7369b388c5，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 c6dc097b96ff，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train007__append001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train007__append001/baseline/events/c50bb915df0fbe3d7344-ccb00719b1aa/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train007__append001/baseline/events/c50bb915df0fbe3d7344-ccb00719b1aa/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train007__append001/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/continuations/append001`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/be8f1cc7a64b31747f6f30c9cabf04337fba7d26cf6786c38002d17256fc50dc`；源码 digest：`be8f1cc7a64b31747f6f30c9cabf04337fba7d26cf6786c38002d17256fc50dc`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train007__append001"}

初始权重 / 恢复：{"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 6000, "checkpoint_policy": {"mode": "steps", "steps": [9000, 12000]}, "dataset_cursor": "retain", "gpus": [0, 1], "learning_rate": 1e-05, "optimizer": "retain", "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step006000/checkpoint", "parent_checkpoint_sha256": "81c32471c0d8ac90148dddea01672c8e802ec44f51603ea063142240e38830aa", "parent_gpus": [0, 2], "parent_job_sha256": "32202028e02762c050159d0a160cfeca2fbed639e99ead7a68558576e1f59951", "parent_recipe_sha256": "6cebe91315e153dba548d3ecbc499985ec1a4308e53e14c25ab1e15cbd75fc6e", "parent_step": 6000, "rng": "retain", "scheduler": "constant", "scheduler_policy": "explicit-new-phase", "training_state_sha256": {"dataset_state_rank0.json": "7b42fbaa31e0654614faccfe6958743a1dac41aabd807d1f5ce8832025768c84", "dataset_state_rank1.json": "71a0dcfa5bee8d00670ae4587e6680da211339036dffba7a8b06290d26f67a79", "optimizer.pt": "5502d6be76fd1f6bf02f0eb7a0f0c902f9ad18d2d696b8df8474b38d60bafb1f", "rng_state_0.pth": "2b386d5a72c230e9beb38173e30f79f155499cc8a57a0e1c2e4bb613db44d96e", "rng_state_1.pth": "fb63b0f6d55e400c7a8eecf4106c3fb7a3b389e1cbed9bffa25aeb25c1758803", "scheduler.pt": "2c960d31406b345d9ea0d680e904d6145dbe0fc3b960fbf26ae378848e83ec25", "trainer_state.json": "476ab155a92ddc47b264d52cb814e123155faf61ede0d76b1f7c83cc54aabcc0"}, "warmup_ratio": 0}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step006000/checkpoint", "sha256": "81c32471c0d8ac90148dddea01672c8e802ec44f51603ea063142240e38830aa"}

原始指标：已归档；step 范围 6001–12000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 12000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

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
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 1e-05, "max_steps": 12000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 7 |
| global_batch_size | 16 |
| gpus | [0, 1] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 12000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.0 / N1.7：追加训练 6000→12000，保留优化器与采样进度 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train007 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| stage_selection | {"execution": "continuous", "language": "task", "registry_sha256": "ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0", "stage_ids": ["task040_b57d225aa65a"]} |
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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 6000 | 0 | 0 | 4.3423256e+10 | 43423256064 / 43423256064 |
| flow_loss.base | 6000 | 0 | 0 | 0.044043192 | 0.019286477 / 0.10902766 |
| flow_loss.left_arm | 6000 | 0 | 0 | 0.0059373787 | 0.0018053485 / 0.036275489 |
| flow_loss.left_gripper | 6000 | 0 | 0 | 0.0046126543 | 0.0015116881 / 0.061005417 |
| flow_loss.right_arm | 6000 | 0 | 0 | 0.013179571 | 0.0044188803 / 0.054877558 |
| flow_loss.right_gripper | 6000 | 0 | 0 | 0.057385802 | 0.0049921281 / 0.24236584 |
| flow_loss.torso | 6000 | 0 | 0 | 0.0083517715 | 0.002662939 / 0.044636451 |
| flow_loss.total | 6000 | 0 | 0 | 0.015711033 | 0.0070349973 / 0.048845395 |
| global_gradient_norm | 6000 | 0 | 0 | 0.28616518 | 0.13855238 / 0.56599122 |
| gradient_norms.action_head.action_decoder.layer1.W | 6000 | 0 | 0 | 0.087538092 | 0.039177474 / 0.16556408 |
| gradient_norms.action_head.action_encoder.W1.W | 6000 | 0 | 0 | 0.02018147 | 0.009698811 / 0.074610457 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 6000 | 0 | 0 | 0.0074783907 | 0.0032120098 / 0.031456657 |
| gradient_norms.action_head.position_embedding.weight | 6000 | 0 | 0 | 0.0021532657 | 0.00032661358 / 0.031008687 |
| gradient_norms.action_head.state_encoder.layer1.W | 6000 | 0 | 0 | 0.013508779 | 0.0038962567 / 0.18156224 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 6000 | 0 | 0 | 0.00067595322 | 7.816952e-05 / 0.0043492322 |
| gradient_norms.action_head.vlln.weight | 6000 | 0 | 0 | 0.001301231 | 0.00045003751 / 0.0070824195 |
| lr | 6000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| lr_used | 6000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| samples_per_second | 6000 | 0 | 0 | 43.103487 | 0.68483582 / 48.926337 |
| step_seconds | 6000 | 0 | 0 | 1.7275265 | 1.3077521 / 93.46109 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 6000 | 0.015711033 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/continuations/append001/step012000/checkpoint |
| 9000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/continuations/append001/step009000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train008 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train008/baseline/events/945faad1df655811228d-f4c8fd94291a/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train008/baseline/events/945faad1df655811228d-f4c8fd94291a/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train008/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/20d57ceb17f0c4a26e16098dae7e3a88fda04748a22a5506be331b57de9a9d6a`；源码 digest：`20d57ceb17f0c4a26e16098dae7e3a88fda04748a22a5506be331b57de9a9d6a`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train008"}

初始权重 / 恢复：{"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 12000, "batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "checkpoint_policy": {"mode": "steps", "steps": [18000, 24000]}, "dataset_cursor": "retain", "gpus": [3], "learning_rate": 1e-05, "notes": "V0.0/v075 抓袋专项：原12k完整Adam/RNG/采样游标同配方追加至24k；GPU3单卡Batch64，保留18k/24k。", "optimizer": "retain", "parent_batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step012000/checkpoint", "parent_checkpoint_sha256": "9ee7c3409820916d3594422fd1b97ab8fd3e3559e40c60bc1a5e8fdabf744e3c", "parent_gpus": [0], "parent_job_sha256": "0ba6a819b108b3b19d9d7f686b5cd69a521ad035b4f9a64b2e97307ba8dd1635", "parent_recipe_sha256": "d0040d54fac52836091757dc2b848ce5cbb460c6bb80d7f9d47b7e64e1042924", "parent_step": 12000, "rng": "retain", "scheduler": "constant", "scheduler_policy": "explicit-new-phase", "storage": "in-place-v1", "training_state_sha256": {"dataset_state.json": "f06c65ba72ef5e1f7534fb911b0de004ef45ed9ee2b9cf02f18e336873238189", "optimizer.pt": "2d9afba820c5e102acaf47d37a4b31d6e02b1b307bb9ac62135cb656b8d09b5a", "rng_state.pth": "8b45714f4bdb2c8221da011d01ae8d67ad73cc3dce64006cbfc86329f0151d2c", "scheduler.pt": "728e032320fa69911850c85df9be30091cd984353e8a7417f851c9a7c183fff3", "trainer_state.json": "31e89459f88fd3ff2be0d2f05efdf4183821ef29da540edabe01f92355b3184b"}, "warmup_ratio": 0}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step012000/checkpoint", "sha256": "9ee7c3409820916d3594422fd1b97ab8fd3e3559e40c60bc1a5e8fdabf744e3c"}

原始指标：已归档；step 范围 1–20000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 24000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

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
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 8, "gradient_accumulation_steps": 8, "learning_rate": 1e-05, "max_steps": 24000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 8 |
| global_batch_size | 8 |
| gpus | [3] |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 24000 |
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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 20000 | 0 | 0 | 3.6925956e+10 | 32050391040 / 36937095680 |
| flow_loss.base | 20000 | 0 | 0 | 0.053856042 | 0.0098133807 / 1.1067062 |
| flow_loss.left_arm | 20000 | 0 | 0 | 0.014044969 | 0.0010867634 / 1.0462322 |
| flow_loss.left_gripper | 20000 | 0 | 0 | 0.013453773 | 0.0007925416 / 1.0865498 |
| flow_loss.right_arm | 20000 | 0 | 0 | 0.022336845 | 0.0023807383 / 1.0688671 |
| flow_loss.right_gripper | 20000 | 0 | 0 | 0.058943556 | 0.0023726933 / 2.125747 |
| flow_loss.torso | 20000 | 0 | 0 | 0.02517484 | 0.0021090871 / 1.10305 |
| flow_loss.total | 20000 | 0 | 0 | 0.02562337 | 0.0048089526 / 1.0947592 |
| global_gradient_norm | 20000 | 0 | 0 | 0.30444536 | 0.09091372 / 2.693135 |
| gradient_norms.action_head.action_decoder.layer1.W | 20000 | 0 | 0 | 0.097430526 | 0.026807802 / 0.45558581 |
| gradient_norms.action_head.action_encoder.W1.W | 20000 | 0 | 0 | 0.022300995 | 0.0013563833 / 0.094370194 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 20000 | 0 | 0 | 0.0070382011 | 0.0021916074 / 0.030419096 |
| gradient_norms.action_head.position_embedding.weight | 20000 | 0 | 0 | 0.0030611488 | 0.00027655199 / 0.051339794 |
| gradient_norms.action_head.state_encoder.layer1.W | 20000 | 0 | 0 | 0.016585992 | 8.7397973e-05 / 0.26842824 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 20000 | 0 | 0 | 0.00067844029 | 6.3314124e-05 / 0.010524881 |
| gradient_norms.action_head.vlln.weight | 20000 | 0 | 0 | 0.0013316177 | 0.00019964454 / 0.017046137 |
| lr | 20000 | 1 | 0 | 2.2e-05 | 0 / 0.0001 |
| lr_used | 20000 | 1 | 0 | 2.2e-05 | 0 / 0.0001 |
| samples_per_second | 20000 | 0 | 0 | 24.242658 | 0.67846923 / 28.07487 |
| step_seconds | 20000 | 0 | 0 | 3.353049 | 2.2796187 / 94.329996 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 20000 | 0.02562337 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 20000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step020000/checkpoint |
| 18000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step018000/checkpoint |
| 14000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step014000/checkpoint |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step012000/checkpoint |
| 9000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step009000/checkpoint |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/step004000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train008__step020000 | 4ce307fa2515 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step020000 | 4de9b644b63b | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step020000 | 75dd8e6f6771 | complete | 2 | 1 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step012000 | 8aded4481097 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step012000 | c739d2d9eec0 | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step006000 | 7001c486b01e | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step012000 | dc1ec465e57c | complete | 2 | 1 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step012000 | 0b59d83ecee1 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step012000 | 64e940f381e3 | complete | 4 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step020000 | 18c95e25cc3e | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step012000 | 6c6ce242ee38 | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step012000 | 9f72e33fe849 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step020000 | 7a570e163462 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step012000 | 814293ae6092 | complete | 2 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train008__step020000 | 0237c8ce6d67 | complete | 1 | 0 | 不适用（阶段诊断（非完整任务成绩）） |

作业 4ce307fa2515，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 4de9b644b63b，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 75dd8e6f6771，阶段诊断（非完整任务成绩）：成功 1/2 有效；无效 0；未到达 0。


作业 8aded4481097，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 c739d2d9eec0，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 7001c486b01e，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 dc1ec465e57c，阶段诊断（非完整任务成绩）：成功 1/2 有效；无效 0；未到达 0。


作业 0b59d83ecee1，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 64e940f381e3，阶段诊断（非完整任务成绩）：成功 0/4 有效；无效 0；未到达 0。


作业 18c95e25cc3e，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 6c6ce242ee38，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


作业 9f72e33fe849，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 7a570e163462，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 814293ae6092，阶段诊断（非完整任务成绩）：成功 0/2 有效；无效 0；未到达 0。


作业 0237c8ce6d67，阶段诊断（非完整任务成绩）：成功 0/1 有效；无效 0；未到达 0。


固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train009 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009/baseline/events/ce0f8e1951ff49ea9933-ec32eea96e92/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009/baseline/events/ce0f8e1951ff49ea9933-ec32eea96e92/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/1833eeaf8d8a9a4630c87779eede4f32381a38c1776d92897b5d4be16d434585`；源码 digest：`1833eeaf8d8a9a4630c87779eede4f32381a38c1776d92897b5d4be16d434585`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train009"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–20000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 20000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train009__preflight001 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | False |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 0.0001, "max_steps": 20000, "num_shards_per_epoch": 100000, "save_steps": 5000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 9 |
| global_batch_size | 16 |
| gpus | [0, 1] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 20000 |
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
| cuda_peak_bytes | 20000 | 0 | 0 | 4.3417882e+10 | 38527934976 / 43418126336 |
| flow_loss.base | 20000 | 0 | 0 | 0.10766499 | 0.031683015 / 1.2662491 |
| flow_loss.left_arm | 20000 | 0 | 0 | 0.02364609 | 0.00078962567 / 1.0691536 |
| flow_loss.left_gripper | 20000 | 0 | 0 | 0.020278292 | 0.00047271764 / 1.1681879 |
| flow_loss.right_arm | 20000 | 0 | 0 | 0.028418955 | 0.0016504094 / 1.1146778 |
| flow_loss.right_gripper | 20000 | 0 | 0 | 0.071938695 | 0.0013165519 / 2.1905361 |
| flow_loss.torso | 20000 | 0 | 0 | 0.035273547 | 0.0016558588 / 1.1023354 |
| flow_loss.total | 20000 | 0 | 0 | 0.040033107 | 0.0075709966 / 1.131197 |
| global_gradient_norm | 20000 | 0 | 0 | 0.2934036 | 0.060934469 / 2.6141658 |
| gradient_norms.action_head.action_decoder.layer1.W | 20000 | 0 | 0 | 0.078672916 | 0.015147407 / 0.47460023 |
| gradient_norms.action_head.action_encoder.W1.W | 20000 | 0 | 0 | 0.02193534 | 0.0014293802 / 0.11014216 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 20000 | 0 | 0 | 0.0084553968 | 0.002029425 / 0.038506407 |
| gradient_norms.action_head.position_embedding.weight | 20000 | 0 | 0 | 0.0028090397 | 7.6614437e-05 / 0.052976675 |
| gradient_norms.action_head.state_encoder.layer1.W | 20000 | 0 | 0 | 0.017072221 | 6.3354259e-05 / 0.12029602 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 20000 | 0 | 0 | 0.00072004659 | 2.6644981e-05 / 0.0096485699 |
| gradient_norms.action_head.vlln.weight | 20000 | 0 | 0 | 0.00096676946 | 0.00021026532 / 0.0082831113 |
| lr | 20000 | 1 | 0 | 5e-05 | 0 / 0.0001 |
| lr_used | 20000 | 1 | 0 | 5e-05 | 0 / 0.0001 |
| samples_per_second | 20000 | 0 | 0 | 42.668475 | 0.67411504 / 52.654327 |
| step_seconds | 20000 | 0 | 0 | 2.1770615 | 1.219779 / 95.042457 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 20000 | 0.040033107 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 20000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint |
| 15000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step015000/checkpoint |
| 10000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step010000/checkpoint |
| 5000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step005000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train009__step020000 | 719827d55006 | complete | 7 | 0 | 0 |
| b1k2026__v0__v00__train009__step015000 | 0ddde8cb47b9 | paused | 2 | 0 | 0 |
| b1k2026__v0__v00__train009__step025000 | 9fa746a2d250 | failed | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step020000 | ce825e6e0099 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train009__step030000 | f16ea76cebe4 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step010000 | 292e45aef146 | paused | 0 | 0 | 未记录 |
| b1k2026__v0__v00__train009__step020000 | 92da5a9da8d5 | complete | 5 | 0 | 0 |
| b1k2026__v0__v00__train009__step005000 | 8598f100e5ef | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step015000 | cc8ffcfea040 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step020000 | 7e25517e0311 | complete | 10 | 3 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train009__step020000 | b0ded3c75cd8 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train009__step025000 | 909d51312231 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step030000 | c24833597ad6 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step020000 | 4f069ed91379 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |

作业 ce825e6e0099，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 7e25517e0311，阶段诊断（非完整任务成绩）：成功 3/10 有效；无效 0；未到达 0。


作业 b0ded3c75cd8，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 4f069ed91379，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train009__append001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009__append001/baseline/events/0968e8ec4c98eab8c6fc-f6a4e271a395/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009__append001/baseline/events/0968e8ec4c98eab8c6fc-f6a4e271a395/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009__append001/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/append001`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/472d8dec2245cfb4580de1137555b9821522dafc999a4321bcf6b64e9b4a1b16`；源码 digest：`472d8dec2245cfb4580de1137555b9821522dafc999a4321bcf6b64e9b4a1b16`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train009__append001"}

初始权重 / 恢复：{"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 20000, "batch": {"accumulation": 4, "effective": 64, "microbatch": 8, "world_size": 2}, "checkpoint_policy": {"interval": 5000, "mode": "interval"}, "dataset_cursor": "retain", "gpus": [0, 1], "learning_rate": 0.0001, "optimizer": "retain", "parent_batch": {"accumulation": 4, "effective": 64, "microbatch": 8, "world_size": 2}, "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "parent_checkpoint_sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8", "parent_gpus": [0, 1], "parent_recipe_sha256": "e575fd7b28e88676224b3a91fd697fea0e14eefdb449b7d2be8c802038d6ce7b", "parent_step": 20000, "rng": "retain", "scheduler": "cosine", "scheduler_policy": "explicit-new-phase", "training_state_sha256": {"dataset_state_rank0.json": "869933b4d70250ea37849c343c7765f95fc7f2ebe7cdeb0e318d837a3660fec5", "dataset_state_rank1.json": "376b658e579b77a8f8990c1487a4a6141093d2958444e9509990a7fe68062664", "optimizer.pt": "58a5e90de764a249939849c1b22d3d1b627e8ef5e8d441c72cf47091eacdfa91", "rng_state_0.pth": "3d4243dd2375af3135ceba63154b0a5eb2389ef0b50a32b3aa4d4607797937af", "rng_state_1.pth": "2eddac62fb389280b2f968fb389b2f020ab611a61dfccd6ee5e86c05eb9e3a59", "scheduler.pt": "7fa802a80def971b73ec74284a6aa44d0b2ea101bd38ed41a3b1c1a0b4001f00", "trainer_state.json": "02b89cb8b1ac298fcdd29881b3a0cf39c65c3eab629deb0aaa69efa7f051e5a1"}, "warmup_ratio": 0.05}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8"}

原始指标：已归档；step 范围 20001–33766；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 40000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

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
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 0.0001, "max_steps": 40000, "num_shards_per_epoch": 100000, "save_steps": 5000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 9 |
| global_batch_size | 16 |
| gpus | [0, 1] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 40000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | Train009 append001：沿用原配方，从20000追加到40000步，保留Adam/RNG/采样游标 |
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
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 0, "tf32": true, "use_ddp": true} |
| training.bf16 | True |
| training.eval_strategy | no |
| training.fp16 | False |
| training.logging_steps | 10 |
| training.lr_scheduler_type | cosine |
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
| warmup_ratio | 0.05 |
| weight_decay | 1e-05 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 13766 | 0 | 0 | 4.3427844e+10 | 43427843584 / 43427843584 |
| flow_loss.base | 13766 | 0 | 0 | 0.080097812 | 0.033820228 / 0.18643433 |
| flow_loss.left_arm | 13766 | 0 | 0 | 0.0072169192 | 0.00093139871 / 0.046543017 |
| flow_loss.left_gripper | 13766 | 0 | 0 | 0.0034555382 | 0.00056334276 / 0.049873421 |
| flow_loss.right_arm | 13766 | 0 | 0 | 0.011465632 | 0.00235041 / 0.050988883 |
| flow_loss.right_gripper | 13766 | 0 | 0 | 0.04424648 | 0.0019974704 / 0.33911213 |
| flow_loss.torso | 13766 | 0 | 0 | 0.015085946 | 0.0019703653 / 0.076654064 |
| flow_loss.total | 13766 | 0 | 0 | 0.020831178 | 0.0081032634 / 0.070130348 |
| global_gradient_norm | 13766 | 0 | 0 | 0.19046408 | 0.070928916 / 0.49908882 |
| gradient_norms.action_head.action_decoder.layer1.W | 13766 | 0 | 0 | 0.03495411 | 0.01465081 / 0.089897878 |
| gradient_norms.action_head.action_encoder.W1.W | 13766 | 0 | 0 | 0.015331271 | 0.0058137444 / 0.067924403 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 13766 | 0 | 0 | 0.0088914833 | 0.0019410438 / 0.073070638 |
| gradient_norms.action_head.position_embedding.weight | 13766 | 0 | 0 | 0.00051017046 | 7.3105781e-05 / 0.0083250999 |
| gradient_norms.action_head.state_encoder.layer1.W | 13766 | 0 | 0 | 0.015254735 | 0.004404021 / 0.3046385 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 13766 | 0 | 0 | 0.00072614722 | 3.8993792e-05 / 0.0075910962 |
| gradient_norms.action_head.vlln.weight | 13766 | 0 | 0 | 0.00078602348 | 0.00027216217 / 0.0087404931 |
| lr | 13766 | 0 | 0 | 6.8841699e-05 | 1e-07 / 0.0001 |
| lr_used | 13766 | 1 | 0 | 6.8839934e-05 | 0 / 0.0001 |
| samples_per_second | 13766 | 0 | 0 | 42.109312 | 0.57393812 / 49.219021 |
| step_seconds | 13766 | 0 | 0 | 2.1580513 | 1.3006966 / 111.87429 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 13766 | 0.020831178 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 33766 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/append001/step033766/checkpoint |
| 30000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/append001/step030000/checkpoint |
| 25000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/append001/step025000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train009__correction001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009__correction001/baseline/events/9d423514cf616c4266e1-7066b117040b/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009__correction001/baseline/events/9d423514cf616c4266e1-7066b117040b/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009__correction001/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/correction001`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/996c698b785a9f8a8b20eb4fe1aa475108abfe78559fe1e9a49eef07b53779fb`；源码 digest：`996c698b785a9f8a8b20eb4fe1aa475108abfe78559fe1e9a49eef07b53779fb`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train009__correction001"}

初始权重 / 恢复：{"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 20000, "batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "checkpoint_policy": {"mode": "steps", "steps": [25000, 30000, 40000]}, "correction_id": "correction001", "cursor_parent_world": 2, "dataset_cursor": "merge-or-partition-original-streams", "gpus": [3], "learning_rate": 1e-05, "notes": "V0.0 / N1.7：009原20k低学习率纠正，保留Adam与采样游标；plan-v061/train009-low-lr", "optimizer": "retain", "parent_batch": {"accumulation": 4, "effective": 64, "microbatch": 8, "world_size": 2}, "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "parent_checkpoint_sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8", "parent_gpus": [0, 1], "parent_job_path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/job.json", "parent_job_sha256": "de1175fbef53c582bf20053f11f9265d7b7900aff288be30a88cae621ed60d1d", "parent_recipe_sha256": "e575fd7b28e88676224b3a91fd697fea0e14eefdb449b7d2be8c802038d6ce7b", "parent_step": 20000, "rng": "parent-rank-modulo", "scheduler": "constant", "scheduler_policy": "explicit-new-phase", "storage": "correction-v1", "topology_policy": "elastic-cursor-v1", "training_state_sha256": {"dataset_state_rank0.json": "869933b4d70250ea37849c343c7765f95fc7f2ebe7cdeb0e318d837a3660fec5", "dataset_state_rank1.json": "376b658e579b77a8f8990c1487a4a6141093d2958444e9509990a7fe68062664", "optimizer.pt": "58a5e90de764a249939849c1b22d3d1b627e8ef5e8d441c72cf47091eacdfa91", "rng_state_0.pth": "3d4243dd2375af3135ceba63154b0a5eb2389ef0b50a32b3aa4d4607797937af", "rng_state_1.pth": "2eddac62fb389280b2f968fb389b2f020ab611a61dfccd6ee5e86c05eb9e3a59", "scheduler.pt": "7fa802a80def971b73ec74284a6aa44d0b2ea101bd38ed41a3b1c1a0b4001f00", "trainer_state.json": "02b89cb8b1ac298fcdd29881b3a0cf39c65c3eab629deb0aaa69efa7f051e5a1"}, "warmup_ratio": 0}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8"}

原始指标：已归档；step 范围 20001–40000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 40000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 20000 | 0 | 0 | 3.692153e+10 | 36921530368 / 36921530368 |
| flow_loss.base | 20000 | 0 | 0 | 0.062092166 | 0.025460762 / 0.12005355 |
| flow_loss.left_arm | 20000 | 0 | 0 | 0.0040388096 | 0.00076017835 / 0.026518515 |
| flow_loss.left_gripper | 20000 | 0 | 0 | 0.0011614004 | 0.00036421214 / 0.029101163 |
| flow_loss.right_arm | 20000 | 0 | 0 | 0.0076385829 | 0.0017207192 / 0.034383625 |
| flow_loss.right_gripper | 20000 | 0 | 0 | 0.027097507 | 0.0013047348 / 0.2368329 |
| flow_loss.torso | 20000 | 0 | 0 | 0.0083335807 | 0.001880754 / 0.075784326 |
| flow_loss.total | 20000 | 0 | 0 | 0.014330934 | 0.0068491127 / 0.039333564 |
| global_gradient_norm | 20000 | 0 | 0 | 0.16402203 | 0.0797536 / 0.35206968 |
| gradient_norms.action_head.action_decoder.layer1.W | 20000 | 0 | 0 | 0.034867087 | 0.017566934 / 0.073272698 |
| gradient_norms.action_head.action_encoder.W1.W | 20000 | 0 | 0 | 0.01413487 | 0.0057664365 / 0.070922166 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 20000 | 0 | 0 | 0.0052381299 | 0.0020710558 / 0.028865848 |
| gradient_norms.action_head.position_embedding.weight | 20000 | 0 | 0 | 0.00049154561 | 8.7238404e-05 / 0.0078987721 |
| gradient_norms.action_head.state_encoder.layer1.W | 20000 | 0 | 0 | 0.017094361 | 0.0044518439 / 0.21879447 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 20000 | 0 | 0 | 0.00060160098 | 2.8275483e-05 / 0.0055116792 |
| gradient_norms.action_head.vlln.weight | 20000 | 0 | 0 | 0.00094685968 | 0.00032228776 / 0.0061701369 |
| lr | 20000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| lr_used | 20000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| samples_per_second | 20000 | 0 | 0 | 23.631735 | 0.34608425 / 27.002181 |
| step_seconds | 20000 | 0 | 0 | 2.778127 | 2.3701789 / 184.92607 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 20000 | 0.014330934 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 40000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/correction001/step040000/checkpoint |
| 30000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/correction001/step030000/checkpoint |
| 25000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/correction001/step025000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v00__train021 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train021/baseline/events/873bc78798a59183853d-d5abfa6ebe5e/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train021/baseline/events/873bc78798a59183853d-d5abfa6ebe5e/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train021/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train021`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/22893e222c246b1ed4383dbf5320133f8b0f9ac3d00c38a541e0ed90a23b6341`；源码 digest：`22893e222c246b1ed4383dbf5320133f8b0f9ac3d00c38a541e0ed90a23b6341`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v00__train021"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–20000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 20000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 20000 | 0 | 0 | 4.3413186e+10 | 38527934976 / 43413430272 |
| flow_loss.base | 20000 | 0 | 0 | 0.083116752 | 0.017745412 / 1.160563 |
| flow_loss.left_arm | 20000 | 0 | 0 | 0.030516924 | 0.004767357 / 1.0659386 |
| flow_loss.left_gripper | 20000 | 0 | 0 | 0.030412848 | 0.0040604523 / 1.1591127 |
| flow_loss.right_arm | 20000 | 0 | 0 | 0.040465509 | 0.0070959407 / 1.1137588 |
| flow_loss.right_gripper | 20000 | 0 | 0 | 0.084061059 | 0.0079808962 / 2.1287946 |
| flow_loss.torso | 20000 | 0 | 0 | 0.046378988 | 0.006845898 / 1.1064627 |
| flow_loss.total | 20000 | 0 | 0 | 0.045487702 | 0.0096443985 / 1.0987015 |
| global_gradient_norm | 20000 | 0 | 0 | 0.86364829 | 0.11246581 / 3.2602563 |
| gradient_norms.action_head.action_decoder.layer1.W | 20000 | 0 | 0 | 0.26530954 | 0.061832111 / 0.45428857 |
| gradient_norms.action_head.action_encoder.W1.W | 20000 | 0 | 0 | 0.038573886 | 0.0013254496 / 0.12572677 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 20000 | 0 | 0 | 0.015879657 | 0.0046086893 / 0.060535144 |
| gradient_norms.action_head.position_embedding.weight | 20000 | 0 | 0 | 0.015380055 | 0.00040468856 / 0.09132836 |
| gradient_norms.action_head.state_encoder.layer1.W | 20000 | 0 | 0 | 0.024697888 | 6.8746231e-05 / 0.2006449 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 20000 | 0 | 0 | 0.0010383382 | 9.0442445e-05 / 0.011093649 |
| gradient_norms.action_head.vlln.weight | 20000 | 0 | 0 | 0.0023668232 | 0.00025492191 / 0.010266081 |
| lr | 20000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| lr_used | 20000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| samples_per_second | 20000 | 0 | 0 | 44.743654 | 0.81646555 / 51.288935 |
| step_seconds | 20000 | 0 | 0 | 1.6620085 | 1.2396755 / 78.384364 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 20000 | 0.045487702 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 20000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train021/step020000/checkpoint |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train021/step012000/checkpoint |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train021/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train021/step004000/checkpoint |

### 闭环评估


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

## b1k2026__v0__v01__train001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v01__train001/baseline/events/db593d17c5e70165be7e-e0c3cbf18783/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v01__train001/baseline/events/db593d17c5e70165be7e-e0c3cbf18783/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v01__train001/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/3964519a0e685fc77f2fd2fd978253644a37d9f606ec7f915de5ec1947b937a2`；源码 digest：`3964519a0e685fc77f2fd2fd978253644a37d9f606ec7f915de5ec1947b937a2`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v01__train001"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–20000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 20000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 20000 | 0 | 0 | 4.3505765e+10 | 38562391552 / 43506012160 |
| flow_loss.base | 20000 | 0 | 0 | 0.077166095 | 0.014875238 / 1.1604122 |
| flow_loss.left_arm | 20000 | 0 | 0 | 0.025192706 | 0.002508021 / 1.0659232 |
| flow_loss.left_gripper | 20000 | 0 | 0 | 0.024884001 | 0.0017967311 / 1.1571388 |
| flow_loss.right_arm | 20000 | 0 | 0 | 0.035245809 | 0.004820325 / 1.1135378 |
| flow_loss.right_gripper | 20000 | 0 | 0 | 0.078279803 | 0.0044564543 / 2.1287946 |
| flow_loss.torso | 20000 | 0 | 0 | 0.040840945 | 0.0045415268 / 1.1044378 |
| flow_loss.total | 20000 | 0 | 0 | 0.04004763 | 0.007995496 / 1.0984963 |
| global_gradient_norm | 20000 | 0 | 0 | 0.71531619 | 0.16590819 / 3.0580397 |
| gradient_norms.action_head.action_decoder.layer1.W | 20000 | 0 | 0 | 0.18524045 | 0.041515857 / 0.46125785 |
| gradient_norms.action_head.action_encoder.W1.W | 20000 | 0 | 0 | 0.031878812 | 0.0013289471 / 0.12248395 |
| gradient_norms.action_head.kinematic_spatial.node_in.weight | 19999 | 0 | 1 | 0.0014784798 | 3.4582613e-06 / 0.008779807 |
| gradient_norms.action_head.kinematic_spatial.out.weight | 1 | 0 | 19999 | 0.10735422 | 0.10735422 / 0.10735422 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 20000 | 0 | 0 | 0.012732324 | 0.0033935481 / 0.049392633 |
| gradient_norms.action_head.position_embedding.weight | 20000 | 0 | 0 | 0.014329419 | 0.00040948502 / 0.094396017 |
| gradient_norms.action_head.state_encoder.layer1.W | 20000 | 0 | 0 | 0.031263744 | 6.8582332e-05 / 0.39083582 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 20000 | 0 | 0 | 0.00094781864 | 9.786569e-05 / 0.0073014139 |
| gradient_norms.action_head.vlln.weight | 20000 | 0 | 0 | 0.002218976 | 0.00025477499 / 0.011254866 |
| lr | 20000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| lr_used | 20000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| samples_per_second | 20000 | 0 | 0 | 41.703323 | 0.7545774 / 47.609489 |
| step_seconds | 20000 | 0 | 0 | 1.7822515 | 1.3331594 / 84.951164 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 20000 | 0.04004763 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 20000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001/step020000/checkpoint |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001/step012000/checkpoint |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001/step004000/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v01__train002 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v01__train002/baseline/events/51f673f9c9bddc8b34b5-d3dd94a41944/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v01__train002/baseline/events/51f673f9c9bddc8b34b5-d3dd94a41944/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v01__train002/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train002`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/f90ba55579cfcb585d99c3a4b3e509eb0df55429533942128ddaa3bcdb02f3be`；源码 digest：`f90ba55579cfcb585d99c3a4b3e509eb0df55429533942128ddaa3bcdb02f3be`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v01__train002"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"}

原始指标：已归档；step 范围 1–1770；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 20000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v01__train002__preflight001 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| calibration_decision | {"path": "/nvme3/projects/memory_vla/outputs/artifact-ce29796dbd99dba7e688c2fe/calibration-decision-v098.json", "sha256": "c205eb09ea0c4006b62524687e2bddfae19fed66d1efa377f7de929caa914c4f"} |
| checkpoint_steps | [4000, 6000, 12000, 20000] |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | False |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 1e-05, "max_steps": 20000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 2 |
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
| notes | V0.1 / 原通用N1.7：仅阶段global_random采样对照，独立同base初始化20k |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v01__train002 |
| sampling_mode | global_random |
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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 1770 | 0 | 0 | 4.3503219e+10 | 38562391552 / 43506012160 |
| flow_loss.base | 1770 | 0 | 0 | 0.31679221 | 0.058774648 / 1.1420863 |
| flow_loss.left_arm | 1770 | 0 | 0 | 0.16365824 | 0.013593732 / 1.0659632 |
| flow_loss.left_gripper | 1770 | 0 | 0 | 0.17663035 | 0.012446937 / 1.1599353 |
| flow_loss.right_arm | 1770 | 0 | 0 | 0.19065767 | 0.021050978 / 1.1064455 |
| flow_loss.right_gripper | 1770 | 0 | 0 | 0.3053153 | 0.035311993 / 2.1679392 |
| flow_loss.torso | 1770 | 0 | 0 | 0.21868851 | 0.030141222 / 1.0911583 |
| flow_loss.total | 1770 | 0 | 0 | 0.20814294 | 0.028909532 / 1.0912896 |
| global_gradient_norm | 1770 | 0 | 0 | 1.4720346 | 0.15427198 / 2.6365895 |
| gradient_norms.action_head.action_decoder.layer1.W | 1770 | 0 | 0 | 0.3000762 | 0.066201933 / 0.45927584 |
| gradient_norms.action_head.action_encoder.W1.W | 1770 | 0 | 0 | 0.045089079 | 0.0014756438 / 0.10395438 |
| gradient_norms.action_head.kinematic_spatial.node_in.weight | 1769 | 0 | 1 | 0.0010664525 | 3.745258e-06 / 0.0038510214 |
| gradient_norms.action_head.kinematic_spatial.out.weight | 1 | 0 | 1769 | 0.12428387 | 0.12428387 / 0.12428387 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 1770 | 0 | 0 | 0.01728742 | 0.005384794 / 0.037848368 |
| gradient_norms.action_head.position_embedding.weight | 1770 | 0 | 0 | 0.030835434 | 0.00046064597 / 0.061067544 |
| gradient_norms.action_head.state_encoder.layer1.W | 1770 | 0 | 0 | 0.021768817 | 0.0001804429 / 0.085366569 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 1770 | 0 | 0 | 0.0017210777 | 7.7160839e-05 / 0.0070103873 |
| gradient_norms.action_head.vlln.weight | 1770 | 0 | 0 | 0.0034153945 | 0.00028756959 / 0.0084011536 |
| lr | 1770 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| lr_used | 1770 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| samples_per_second | 1770 | 0 | 0 | 42.677157 | 0.66134658 / 47.736159 |
| step_seconds | 1770 | 0 | 0 | 2.3331999 | 1.3395693 / 96.113833 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 1770 | 0.20814294 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 1770 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train002/step001770/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## b1k2026__v0__v02__train001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v02__train001/baseline/events/f56256997d40b829128d-df9ec93852db/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v02__train001/baseline/events/f56256997d40b829128d-df9ec93852db/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v02__train001/baseline/latest.json)。

原始输出：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001`；源码：`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/c77517465c9831a699ee803ce34036a21304444803af59df7686e0fbfe027fc0`；源码 digest：`c77517465c9831a699ee803ce34036a21304444803af59df7686e0fbfe027fc0`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": null, "test_id": null, "experiment_id": null, "training_id": null, "run": "b1k2026__v0__v02__train001"}

初始权重 / 恢复：{"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8"}

原始指标：已归档；step 范围 1–2000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 2000；原始配置 steps 未记录。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| base_checkpoint | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint |
| base_sha256 | 2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8 |
| benchmark | b1k2026 |
| checkpoint_steps | [500, 1000, 2000] |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | False |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 8, "gradient_accumulation_steps": 8, "learning_rate": 1e-05, "max_steps": 2000, "num_shards_per_epoch": 100000, "save_steps": 500, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 1 |
| global_batch_size | 8 |
| gpus | [3] |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 2000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.2 Train009原20k权重初始化FK短续训；fresh optimizer，额外2000步，无额外对照。 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| run_id | b1k2026__v0__v02__train001 |
| sampling_mode | global_random |
| sampling_phase | 0 |
| save_steps | 500 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "constant", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": false} |
| training.bf16 | True |
| training.eval_strategy | no |
| training.fp16 | False |
| training.logging_steps | 10 |
| training.lr_scheduler_type | constant |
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
| version | V_0_2 |
| video_backend | torchcodec |
| warmup_ratio | 0 |
| weight_decay | 1e-05 |
| whole_body_fk | {"geometry_reference": {"path": "/nvme3/projects/memory_vla/outputs/artifact-93a57250ac2dff277e971e07/geometry-manifest.json", "sha256": "d5e06dfcf29bfb7c0adf7ef966710375354b3ac9c62ef320b13ca33610b72f5e"}, "target_ratio": 0.075} |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| cuda_peak_bytes | 2000 | 0 | 0 | 3.693468e+10 | 32050418688 / 36937123328 |
| flow_loss.base | 2000 | 0 | 0 | 0.065558604 | 0.037163101 / 0.12337842 |
| flow_loss.left_arm | 2000 | 0 | 0 | 0.0044014579 | 0.0010666173 / 0.022904292 |
| flow_loss.left_gripper | 2000 | 0 | 0 | 0.0013008753 | 0.00054353406 / 0.016266402 |
| flow_loss.right_arm | 2000 | 0 | 0 | 0.0082697278 | 0.0024589851 / 0.030132085 |
| flow_loss.right_gripper | 2000 | 0 | 0 | 0.028572888 | 0.001661203 / 0.17395842 |
| flow_loss.torso | 2000 | 0 | 0 | 0.0092624334 | 0.0024657268 / 0.063261203 |
| flow_loss.total | 2000 | 0 | 0 | 0.015317287 | 0.0087340299 / 0.035841898 |
| global_gradient_norm | 2000 | 0 | 0 | 0.16018042 | 0.08835467 / 0.29576138 |
| gradient_norms.action_head.action_decoder.layer1.W | 2000 | 0 | 0 | 0.035131134 | 0.019585542 / 0.063291907 |
| gradient_norms.action_head.action_encoder.W1.W | 2000 | 0 | 0 | 0.014313431 | 0.0064035538 / 0.045562223 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 2000 | 0 | 0 | 0.0053279532 | 0.0024296937 / 0.018405447 |
| gradient_norms.action_head.position_embedding.weight | 2000 | 0 | 0 | 0.00052363934 | 0.00010653633 / 0.0066570952 |
| gradient_norms.action_head.state_encoder.layer1.W | 2000 | 0 | 0 | 0.016352301 | 0.0052694073 / 0.16845924 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 2000 | 0 | 0 | 0.00053629588 | 2.8770459e-05 / 0.0035294204 |
| gradient_norms.action_head.vlln.weight | 2000 | 0 | 0 | 0.00082164226 | 0.0003394809 / 0.0034010957 |
| lr | 2000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| lr_used | 2000 | 0 | 0 | 1e-05 | 1e-05 / 1e-05 |
| samples_per_second | 2000 | 0 | 0 | 23.378093 | 0.67544138 / 26.538134 |
| step_seconds | 2000 | 0 | 0 | 4.3333109 | 2.411624 / 94.752857 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| unrecorded | 2000 | 0.015317287 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 2000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001/step002000/checkpoint |
| 1000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001/step001000/checkpoint |
| 500 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001/step000500/checkpoint |

### 闭环评估


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## v1__test01__exp12__run001 / memory_v1 / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v1__test01__exp12__run001/memory_v1/events/0ccef4c49dbe0b917f34-42e09d10fa6e/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v1__test01__exp12__run001/memory_v1/events/0ccef4c49dbe0b917f34-42e09d10fa6e/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v1__test01__exp12__run001/memory_v1/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run001`；源码：`/nvme3/projects/memory_vla/deployments/v1__test01__exp12__run001`；源码 digest：`d85fe9c703970f486abf3465c128594b1cdf27606fb5e5b092d84ad54624ce59`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": "test01", "experiment_id": "exp12", "training_id": "v1__test01__exp12__run001", "run": "v1__test01__exp12__run001"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run001/config/web_launch.json"}

原始指标：未找到；step 范围 None–None；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 2；原始配置 steps 2。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run001/config/web_launch.json"]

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

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |

### 闭环评估

尚未归档已结束且明确绑定本 run / checkpoint 的评估。

## v1__test01__exp12__run005 / memory_v1 / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v1__test01__exp12__run005/memory_v1/events/64f8be004f1ff4d87546-4697e9ecf571/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v1__test01__exp12__run005/memory_v1/events/64f8be004f1ff4d87546-4697e9ecf571/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v1__test01__exp12__run005/memory_v1/latest.json)。

原始输出：`/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005`；源码：`/nvme3/projects/memory_vla/deployments/v1__test01__exp12__run005`；源码 digest：`2c6303abbb99f97da09cce1b3b0ffabf6a7b83bd1ce91bbb7add76ff02f865fc`。

身份字段（直接沿用工作台，不补猜历史编号）：{"model_version": "V_1", "test_id": "test01", "experiment_id": "exp12", "training_id": "v1__test01__exp12__run005", "run": "v1__test01__exp12__run005"}

初始权重 / 恢复：{"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "resume", "optimizer_restored": true, "resume_checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step002000", "resume_record": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/config/web_resume_latest.json", "resume_step": 2000, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/config/ddp.json"}

原始指标：已归档；step 范围 1–6000；重复 step 0；非递增转换 0；范围内缺步 0；不完整尾行 0。

预算记录：当前停止目标 6000；原始配置 steps 6000。终态 completed 只描述本次工作台目标。

### 实际记录配方

字段来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/config/ddp.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k |
| checkpoint_interval | 2000 |
| dataloader_workers | 2 |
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
| original_steps | 6000 |
| scheduler | constant |
| seed | 42 |
| sharding | FULL_SHARD |
| steps | 6000 |
| stop_after_step | 未记录 |
| tasks | [40] |
| train_episodes | 200 |
| training_protocol | memoryvla_openvla_b1k_v1 |
| validation_enabled | False |
| validation_episodes | 0 |
| validation_gpu | 未记录 |
| validation_interval | 500 |
| warmup_steps | 0 |
| weight_decay | 0 |

### 指标覆盖

| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |
| --- | --- | --- | --- | --- | --- |
| body_flow_mse.base | 6000 | 0 | 0 | 0.036843749 | 0.012179079 / 0.16101629 |
| body_flow_mse.left_arm | 6000 | 0 | 0 | 0.001132521 | 8.6842523e-05 / 0.010708035 |
| body_flow_mse.left_gripper | 6000 | 0 | 0 | 0.00042459473 | 0.00014281751 / 0.008886295 |
| body_flow_mse.right_arm | 6000 | 0 | 0 | 0.0037452103 | 0.00031985305 / 0.022594676 |
| body_flow_mse.right_gripper | 6000 | 0 | 0 | 0.029376559 | 0.00023485205 / 0.27321993 |
| body_flow_mse.torso | 6000 | 0 | 0 | 0.0029580055 | 0.00012809227 / 0.039788438 |
| component_grad_norms.action_head.memory_ | 601 | 0 | 5399 | 0.022357067 | 0.0076251281 / 0.33489263 |
| component_grad_norms.action_head.model | 601 | 0 | 5399 | 0.016518747 | 0.0081034321 / 0.12317587 |
| component_grad_norms.backbone | 601 | 0 | 5399 | 0.044459501 | 0.011459067 / 0.48423582 |
| component_grad_norms.memory.cognitive | 601 | 0 | 5399 | 0.0012831066 | 6.3636544e-05 / 0.23729967 |
| component_grad_norms.memory.perceptual | 601 | 0 | 5399 | 0.024959161 | 0.0070001362 / 0.46679637 |
| decisions_per_second_end_to_end | 6000 | 0 | 0 | 10.944567 | 3.4345062 / 13.95051 |
| gradient_norm | 6000 | 0 | 0 | 0.10728152 | 0.037903257 / 1.6362712 |
| gradient_norm_after_clip | 6000 | 0 | 0 | 0.10709747 | 0.037903257 / 1 |
| learning_rate | 601 | 0 | 5399 | 2e-05 | 2e-05 / 2e-05 |
| loss | 6000 | 0 | 0 | 0.0081003713 | 0.0034420813 / 0.036264699 |
| memory_gradients.cognitive.gate_fusion_blocks.proj.bias | 601 | 0 | 5399 | 5.5225503e-06 | 2.4222899e-07 / 0.00097949745 |
| memory_gradients.cognitive.gate_fusion_blocks.proj.weight | 601 | 0 | 5399 | 0.0012494622 | 6.0544487e-05 / 0.22684863 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.k_proj.bias | 601 | 0 | 5399 | 1.0280091e-10 | 1.3634094e-12 / 4.0112848e-08 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.k_proj.weight | 601 | 0 | 5399 | 2.0533997e-06 | 6.7118289e-09 / 0.0010882391 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.q_proj.bias | 601 | 0 | 5399 | 9.4718544e-09 | 2.6245266e-11 / 4.9700861e-06 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.q_proj.weight | 601 | 0 | 5399 | 2.0980584e-06 | 6.7373458e-09 / 0.0011113608 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.v_proj.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.v_proj.weight | 601 | 0 | 5399 | 3.6538624e-05 | 1.7922222e-06 / 0.0096815806 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.k_proj.bias | 601 | 0 | 5399 | 7.7957124e-11 | 1.542219e-12 / 1.4478404e-08 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.k_proj.weight | 601 | 0 | 5399 | 1.0784498e-06 | 1.4696663e-08 / 0.00026398886 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.q_proj.bias | 601 | 0 | 5399 | 2.4177474e-08 | 3.140995e-10 / 6.0164507e-06 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.q_proj.weight | 601 | 0 | 5399 | 1.0949529e-06 | 1.4223713e-08 / 0.00027275161 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.v_proj.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.v_proj.weight | 601 | 0 | 5399 | 0.00020926289 | 1.1375341e-05 / 0.053263552 |
| memory_gradients.cognitive.timestep_encoder.mlp.0.bias | 601 | 0 | 5399 | 2.0896041e-09 | 5.2809646e-11 / 6.6707412e-07 |
| memory_gradients.cognitive.timestep_encoder.mlp.0.weight | 601 | 0 | 5399 | 9.6774604e-08 | 2.439384e-09 / 3.0311368e-05 |
| memory_gradients.cognitive.timestep_encoder.mlp.2.bias | 601 | 0 | 5399 | 1.0752066e-10 | 1.9027078e-12 / 3.1184971e-08 |
| memory_gradients.cognitive.timestep_encoder.mlp.2.weight | 601 | 0 | 5399 | 1.8624953e-07 | 4.5984256e-09 / 5.9949314e-05 |
| memory_gradients.perceptual.gate_fusion_blocks.proj.bias | 601 | 0 | 5399 | 0.00013286326 | 3.8213057e-05 / 0.0016742432 |
| memory_gradients.perceptual.gate_fusion_blocks.proj.weight | 601 | 0 | 5399 | 0.0019907269 | 0.00061018788 / 0.025374239 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.k_proj.bias | 601 | 0 | 5399 | 6.2650087e-10 | 2.7529029e-10 / 2.1607087e-09 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.k_proj.weight | 601 | 0 | 5399 | 6.9038139e-06 | 3.0213321e-06 / 1.6876815e-05 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.q_proj.bias | 601 | 0 | 5399 | 1.9193538e-06 | 6.7229797e-07 / 6.3181183e-06 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.q_proj.weight | 601 | 0 | 5399 | 6.5982825e-06 | 2.9669347e-06 / 1.5332265e-05 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.v_proj.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.v_proj.weight | 601 | 0 | 5399 | 0.0031667531 | 0.00085801829 / 0.049557935 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.weight | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.k_proj.bias | 601 | 0 | 5399 | 7.1197926e-10 | 3.28335e-10 / 2.0411302e-09 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.k_proj.weight | 601 | 0 | 5399 | 8.1593801e-06 | 2.9315017e-06 / 2.1724754e-05 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.q_proj.bias | 601 | 0 | 5399 | 5.36141e-07 | 1.8202132e-07 / 1.6117048e-06 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.q_proj.weight | 601 | 0 | 5399 | 8.0851367e-06 | 3.0173348e-06 / 2.1026661e-05 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.v_proj.bias | 0 | 0 | 6000 | 未记录 | 未记录 / 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.v_proj.weight | 601 | 0 | 5399 | 0.00078330125 | 0.00025832176 / 0.0095914174 |
| memory_gradients.perceptual.timestep_encoder.mlp.0.bias | 601 | 0 | 5399 | 1.9984096e-08 | 6.6786643e-09 / 5.7228544e-08 |
| memory_gradients.perceptual.timestep_encoder.mlp.0.weight | 601 | 0 | 5399 | 3.3009019e-07 | 1.0899895e-07 / 9.5562496e-07 |
| memory_gradients.perceptual.timestep_encoder.mlp.2.bias | 601 | 0 | 5399 | 1.0574842e-09 | 5.1696442e-10 / 3.3339986e-09 |
| memory_gradients.perceptual.timestep_encoder.mlp.2.weight | 601 | 0 | 5399 | 6.3236e-07 | 2.1198844e-07 / 1.8948099e-06 |
| memory_gradients.perceptual_encoder.excite.1.bias | 601 | 0 | 5399 | 5.4437326e-05 | 1.0488548e-05 / 0.00070832274 |
| memory_gradients.perceptual_encoder.excite.1.weight | 601 | 0 | 5399 | 0.00056561923 | 0.00013174371 / 0.0083202375 |
| memory_gradients.perceptual_encoder.excite.3.bias | 601 | 0 | 5399 | 0.00014128166 | 4.4563116e-05 / 0.0018856875 |
| memory_gradients.perceptual_encoder.excite.3.weight | 601 | 0 | 5399 | 0.00016376844 | 5.5343109e-05 / 0.0027789865 |
| memory_gradients.perceptual_encoder.expand.weight | 601 | 0 | 5399 | 0.011398911 | 0.0034982625 / 0.15952681 |
| memory_gradients.perceptual_encoder.reduce.weight | 601 | 0 | 5399 | 0.021076028 | 0.0057230592 / 0.42791912 |
| peak_allocated_gib | 6000 | 0 | 0 | 20.625454 | 14.269424 / 20.628454 |
| seconds | 6000 | 0 | 0 | 15.843907 | 9.175292 / 37.268822 |

### 按原始 epoch 字段汇总

| epoch 原值 | 记录数 | 有限 Loss 均值 |
| --- | --- | --- |
| 0 | 622 | 0.010980408 |
| 1 | 622 | 0.0088102685 |
| 2 | 622 | 0.0085462601 |
| 3 | 622 | 0.0080394692 |
| 4 | 622 | 0.0078169758 |
| 5 | 622 | 0.0076974581 |
| 6 | 622 | 0.0074959379 |
| 7 | 622 | 0.0072505666 |
| 8 | 622 | 0.0070603463 |
| 9 | 402 | 0.0068713038 |

### 工作台列出的 checkpoint

仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。

| optimizer step | 原始路径 |
| --- | --- |
| 6000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step006000 |
| 4000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step004000 |
| 2000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step002000 |

### 闭环评估

- [原始结果](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/9fea9047a06e778a/results.json)：结果文件状态 complete，工作台状态 complete；完成 10/10；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step006000`。

## v1__test01__exp13__run001 / memory_v1 / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v1__test01__exp13__run001/memory_v1/events/d44ca29f5e00898bb3cd-958f37778991/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v1__test01__exp13__run001/memory_v1/events/d44ca29f5e00898bb3cd-958f37778991/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v1__test01__exp13__run001/memory_v1/latest.json)。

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

- [原始结果](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/85718b166932cb57/results.json)：结果文件状态 complete，工作台状态 complete；完成 10/10；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp13__run001/memory_v1/checkpoints/v1__test01__exp13__run001__step016000`。

## v2.1__test01__exp14__run001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2.1__test01__exp14__run001/baseline/events/d5fe737945ed3dfdcd46-680092cc16ac/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2.1__test01__exp14__run001/baseline/events/d5fe737945ed3dfdcd46-680092cc16ac/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2.1__test01__exp14__run001/baseline/latest.json)。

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

- [原始结果](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/66f7c59167f59258/results.json)：结果文件状态 cancelled，工作台状态 cancelled；完成 10/50；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2.1__test01__exp14__run001/run/checkpoints/v2.1__test01__exp14__run001__step006000`。

## v2_1__test02__exp01__run001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2_1__test02__exp01__run001/baseline/events/51d79243d755c7c37fb3-e2583a8073bf/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2_1__test02__exp01__run001/baseline/events/51d79243d755c7c37fb3-e2583a8073bf/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2_1__test02__exp01__run001/baseline/latest.json)。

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

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2_1__test02__exp01__run003/baseline/events/e2da579146b438b47b8d-0f7d425b57c9/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2_1__test02__exp01__run003/baseline/events/e2da579146b438b47b8d-0f7d425b57c9/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2_1__test02__exp01__run003/baseline/latest.json)。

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

- [原始结果](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/evaluations/bbed224e80001c9a/results.json)：结果文件状态 complete，工作台状态 complete；完成 10/10；成功 0/10（分母为原始 official_episodes 字段）；checkpoint `/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v2_1__test02__exp01__run003/run/checkpoints/v2_1__test02__exp01__run003__step005000`。

## v2_1__test02__exp01__run003__preflight001 / baseline / a100

证据：[清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2_1__test02__exp01__run003__preflight001/baseline/events/31e20d304097534b9bfb-79677fd3d4d3/MANIFEST.json)、[实际配方与统计](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2_1__test02__exp01__run003__preflight001/baseline/events/31e20d304097534b9bfb-79677fd3d4d3/workbench.json)、[最近终态](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v2_1__test02__exp01__run003__preflight001/baseline/latest.json)。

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
