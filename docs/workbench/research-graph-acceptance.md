# 研究图谱整理与验收（2026-12-01）

基于 main `12909c8`。本次只整理图谱元数据、工程目录和验收证据；不改 run_id、实验号、训练配置、原始结果或冻结源码，不启动训练或评估。归类文件为 `Output/B1k2026/engineering/graph_defaults.json` 和 `registry.json`，线上通过带 revision 检查的原接口保存；用户已有颜色和备注保留。

## 证据来源与边界

- 实时只读：8765 的 `/api/training/jobs`、`/api/training/detail`、`/api/launch/jobs?benchmark=b1k2026`，检查真实配置、源码摘要、保存点和 policy_identity。
- 固定验证：[夜间报告](../../Output/B1k2026/v0/v00/night-20261201-report.md)，100锚点协议及真实validation job/摘要；原始报告在 `reports/training/runs/a100/<run>/<arm>/training_report.md`。
- 工程性能：[旧批次对照](../../Output/B1k2026/v0/v00/workflow/a100-performance-results.json)、[数据流水线](b1k2026-data-pipeline/report.md)。
- 阶段：[训练预检](b1k2026-stages/14-local-run-results.md)、[官方认证及闭环证据](b1k2026-stages/19-official-stage-results.md)、[最新进展](b1k2026-stages/progress.md)。12:25封存值为初评12/20有效、0成功，不能当20轮终态。
- 本机没有A100上的全部权重目录，通过工作台真实索引核对，不据本机路径缺失判定训练不存在。Ada离线，不推测其运行状态。
- V1/V2.1按已归档配置与实时可见训练整理。历史归档 `v2_1__test02__exp01__run001`（3000步）及 `run003__preflight001` 存在但不在当前作业列表，不伪造线上训练节点；它们分别属于原生Stage1尝试和严格恢复工程预检，保留原报告。V1取消/零步尝试独立列为历史工程尝试，不能充当有效科研对照。LIBERO当前没有真实作业，不创建推测分支。

## B1K2026正式训练

| 原始训练ID | 研究方案 | 一句话目的 | 实际步数/状态 | 关键实际配置 |
| --- | --- | --- | --- | --- |
| b1k2026__v0__v00__train001 | 学习率对照 | 建立Task40完整任务训练基线 | 6000 / complete | LR 0.0001；cosine；2×8×4；stride1 |
| b1k2026__v0__v00__train002 | 学习率对照 | 检查降低学习率能否改善训练效果 | 6000 / complete | LR 0.00001；cosine；4×4×4；stride1 |
| b1k2026__v0__v00__train003 | 学习率对照 | 检查中间学习率的训练效果 | 2000 / failed | LR 0.00003；cosine；4×4×4；stride1 |
| b1k2026__v0__v00__train004 | 调度器对照 | 比较恒定与余弦学习率的效果 | 6000 / complete | LR 0.00001；constant_with_warmup；4×4×4；stride1 |
| b1k2026__v0__v00__train005 | Stride8采样对照 | 比较每八帧取样一次的训练效果 | 6000 / complete | LR 0.0001；cosine；1×64×1；stride8 |
| b1k2026__v0__v00__train007 | 末技能专项训练 | 检验只训练末技能能否学会操作 | 6000 / complete | LR 0.0001；cosine；2×8×4；stride1；task040_b57d225aa65a |

所有正式训练从相同通用N1.7底座独立初始化，不能把排队依赖画成权重继承。Train006仅有工程短训，Train007保留其真实编号。

| 分支 | 有证据的结论 | 待验证 |
| --- | --- | --- |
| 学习率 | Train001/002的6000步固定验证损失0.014349/0.027231；Train003只有2000步0.034211 | 单seed及不同GPU拓扑下不宣称学习率因果；3e-5完整预算及闭环能力 |
| 调度器 | LR1e-5恒定/余弦6000步为0.026741/0.027231，现有完整任务均0成功 | 不能据损失微差认定任务能力提升 |
| 稀疏采样 | Train005为0.013541，原Train001为0.014349；完整任务仍未成功 | 硬件/流水线同时变化，单因素因果及追加预算待验证 |
| 末技能 | Train007完成6000步，阶段验证0.016688 | 阶段验证分布不同，不能直接和完整任务损失比较；真实闭环待验证 |
| 流水线 | 相同Batch64/stride8窗口3.5006→1.7203秒/步，样本/游标/RNG一致 | 不外推任务能力 |
| 阶段认证 | 官方8180余段4/8通过；模型eval004四阶段各0/1 | 官方动作通过不等于模型通过；连续三阶段未认证，初评未终态 |

## 工程实验目录

eng号只标识工程目录条目；legacy_run_id原样保留，不是重编号训练。23次工程训练（含已清理运行目录但保留归档的7次历史短训）和2项评估链路汇总，共25项。新短测008–019均120步，不保存权重；020在step4 CUDA OOM，无checkpoint，不补造权重或评估关联。

| 目录ID | 原始run_id/证据 | 一句话目的 | 实际步数/状态 | 源码摘要 |
| --- | --- | --- | --- | --- |
| eng001 | b1k2026__v0__v00__train005__preflight001 | 测试单卡小批次16的训练速度 | 100 / complete | a5b88f51cc9baa6b0afb9aa66cebddad7e04efe64fe49bd193ebdd12255eb5c5 |
| eng002 | b1k2026__v0__v00__train005__preflight002 | 测试单卡小批次32的训练速度 | 100 / complete | fefaf90b1d2e6d971e74dedee301b9a1687c7b0dce57424896cbc60f03a1de01 |
| eng003 | b1k2026__v0__v00__train005__preflight003 | 测试单卡小批次64的训练速度 | 100 / complete | 62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1 |
| eng004 | b1k2026__v0__v00__train005__preflight004 | 检查关闭梯度重算能否提速 | 60 / complete | 62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1 |
| eng005 | b1k2026__v0__v00__train005__preflight005 | 测试双卡小批次16的训练速度 | 60 / complete | 62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1 |
| eng006 | b1k2026__v0__v00__train005__preflight006 | 测试双卡小批次32的训练速度 | 60 / complete | 62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1 |
| eng007 | b1k2026__v0__v00__train006__preflight001 | 验证双进程数据准备能否减少等待 | 80 / complete | ebd0cde0a4affb7afd49395d1c7ae40baba0e01520c67f689d038be7c78651ee |
| eng008 | docs/workbench/b1k2026-stages/19-official-stage-results.md | 验证八个任务阶段能否恢复并正确执行 | — / partial | 见报告冻结源码 |
| eng009 | docs/workbench/b1k2026-stages/progress.md | 检查阶段评估能否正确录像、暂停和恢复 | — / recorded | 见报告冻结源码 |
| eng010 | b1k2026__v0__v00__train005__preflight007 | 检验稀疏采样训练的断点恢复 | 60 / complete | fb8f887a26ac79ac463ea6e25f9545e45c216b99c8afd4ea0c9b04a9ed3b4b1b |
| eng011 | b1k2026__v0__v00__train007__preflight001 | 检验末技能双卡训练的暂停恢复 | 4 / complete | 681cd6b3c3454f7905b8b10c5150cae6d49609c24638d60aa1f87c2efb8c1651 |
| eng012 | b1k2026__v0__v00__train007__preflight002 | 检验末技能双卡训练的暂停恢复 | 4 / complete | fb8f887a26ac79ac463ea6e25f9545e45c216b99c8afd4ea0c9b04a9ed3b4b1b |
| eng013 | b1k2026__v0__v00__train008__preflight001 | 检查单卡批次64的训练速度 | 120 / complete | 681cd6b3c3454f7905b8b10c5150cae6d49609c24638d60aa1f87c2efb8c1651 |
| eng014 | b1k2026__v0__v00__train009__preflight001 | 检查单卡批次32的训练速度 | 120 / complete | 681cd6b3c3454f7905b8b10c5150cae6d49609c24638d60aa1f87c2efb8c1651 |
| eng015 | b1k2026__v0__v00__train010__preflight001 | 检查单卡批次16的训练速度 | 120 / complete | 681cd6b3c3454f7905b8b10c5150cae6d49609c24638d60aa1f87c2efb8c1651 |
| eng016 | b1k2026__v0__v00__train011__preflight001 | 检查双独立进程批次32的训练速度 | 120 / complete | 681cd6b3c3454f7905b8b10c5150cae6d49609c24638d60aa1f87c2efb8c1651 |
| eng017 | b1k2026__v0__v00__train012__preflight001 | 检查双独立进程批次32的训练速度 | 120 / complete | 681cd6b3c3454f7905b8b10c5150cae6d49609c24638d60aa1f87c2efb8c1651 |
| eng018 | b1k2026__v0__v00__train013__preflight001 | 检查双独立进程批次16的训练速度 | 120 / complete | 681cd6b3c3454f7905b8b10c5150cae6d49609c24638d60aa1f87c2efb8c1651 |
| eng019 | b1k2026__v0__v00__train014__preflight001 | 检查双独立进程批次16的训练速度 | 120 / complete | 681cd6b3c3454f7905b8b10c5150cae6d49609c24638d60aa1f87c2efb8c1651 |
| eng020 | b1k2026__v0__v00__train015__preflight001 | 检查单卡批次32关闭重算的速度 | 120 / complete | fc7cdf1e3bc2b32baeb489ad4a2af890165a59e2a9ba1f3fd7a2a013b218ebaa |
| eng021 | b1k2026__v0__v00__train016__preflight001 | 检查单卡批次64关闭重算的速度 | 120 / complete | fc7cdf1e3bc2b32baeb489ad4a2af890165a59e2a9ba1f3fd7a2a013b218ebaa |
| eng022 | b1k2026__v0__v00__train017__preflight001 | 检查单卡批次96关闭重算的速度 | 120 / complete | 080050d60d95eded77d530047c02b85055a380e01006709541fe474338e2cc3c |
| eng023 | b1k2026__v0__v00__train018__preflight001 | 检查单卡批次128关闭重算的速度 | 120 / complete | 7cd9850bcb190a2456e011ef2861b9511227efa0fa7a65b33c2945fec5c32a6c |
| eng024 | b1k2026__v0__v00__train019__preflight001 | 检查单卡批次160关闭重算的速度 | 120 / complete | 7cd9850bcb190a2456e011ef2861b9511227efa0fa7a65b33c2945fec5c32a6c |
| eng025 | b1k2026__v0__v00__train020__preflight001 | 检查单卡批次192关闭重算的速度 | 4 / failed | 7cd9850bcb190a2456e011ef2861b9511227efa0fa7a65b33c2945fec5c32a6c |

## 历史V1/V2.1

全部保留原始编号。以下已训练记录的科研能力结论统一待验证；取消/零步只记录尝试，不当作成功训练。

| 原始run_id | 研究方案 | 一句话目的 | 实际步数/状态 |
| --- | --- | --- | --- |
| v1__test01__exp13__run001 | 记忆模型扩展 | 检查记忆模型能否扩展到五十任务 | 16000 / completed |
| v1__test01__exp12__run005 | 记忆模型扩展 | 检查记忆模型在Task40上的训练效果 | 6000 / completed |
| v1__test01__exp12__run001 | 历史启动与恢复尝试 | 检查记忆模型启动与严格恢复链路 | 0 / cancelled |
| V_1_memory_task40_train02 | 历史启动与恢复尝试 | 检查记忆模型启动与严格恢复链路 | 0 / cancelled |
| V_1_memory_task0_34_40_train02 | 三任务记忆对照 | 检查记忆模块对三任务训练的影响 | 20000 / completed |
| V_1_memory_task0_34_40_train01 | 历史启动与恢复尝试 | 保留三任务训练的取消启动记录 | 0 / cancelled |
| V_1_baseline_task0_34_40_train02 | 三任务记忆对照 | 建立三个任务联合训练的基线 | 20000 / completed |
| V_1_baseline_task0_34_40_train01 | 历史启动与恢复尝试 | 保留三任务训练的取消启动记录 | 0 / cancelled |
| V_1_bas_task40 | 单任务基线 | 建立Task40的单任务训练基线 | 3000 / completed |
| V_1_bas_task34 | 单任务基线 | 建立Task34的单任务训练基线 | 3000 / completed |
| V_1_bas_task21 | 单任务基线 | 建立Task21的单任务训练基线 | 10000 / completed |
| V_1_bas_task0 | 单任务基线 | 建立Task0的单任务训练基线 | 3000 / completed |
| V_12_memory_task40_train02 | 历史启动与恢复尝试 | 检查记忆模型启动与严格恢复链路 | 0 / cancelled |
| V_12_memory_task40_train01 | 历史启动与恢复尝试 | 检查记忆模型启动与严格恢复链路 | 0 / cancelled |
| v2_1__test02__exp01__run003 | 原生随机采样 | 检查原生随机采样的Stage1效果 | 5000 / paused |
| v2.1__test01__exp14__run001 | 原专家训练 | 建立原专家Stage1训练对照 | 6000 / completed |

## Train → Checkpoint → Task → Eval

以 policy_identity.training_identity 的 run_id、optimizer_step、complete、checkpoint路径和SHA关联；不用备注/显示名猜父节点。16个实际评估均绑定明确保存点；6次正式训练共16个真实保存点（Train003只有2000步）。评估不表示训练互相续训。Task040是评估任务，Train007的stage_id是训练数据阶段，不将两者互换。

| Eval job | 原始训练/step | Task/目录 | 状态 | 完整任务原生结果数/成功 |
| --- | --- | --- | --- | --- |
| da7c36740382 | b1k2026__v0__v00__train005 / 6000 | Output/B1k2026/v0/v00/train005/step006000/eval/task040/eval006 | running | 0 / 0（阶段记录另见19报告，不能用此0作为无评估） |
| 2d6edd39bc03 | b1k2026__v0__v00__train005 / 6000 | Output/B1k2026/v0/v00/train005/step006000/eval/task040/eval005 | running | 0 / 0（阶段记录另见19报告，不能用此0作为无评估） |
| 37f2a230b455 | b1k2026__v0__v00__train005 / 6000 | Output/B1k2026/v0/v00/train005/step006000/eval/task040/eval004 | complete | 0 / 0（阶段记录另见19报告，不能用此0作为无评估） |
| c76ce70ed9fe | b1k2026__v0__v00__train005 / 6000 | Output/B1k2026/v0/v00/train005/step006000/eval/task040/eval003 | paused | 0 / 0（阶段记录另见19报告，不能用此0作为无评估） |
| e041099486c7 | b1k2026__v0__v00__train005 / 6000 | Output/B1k2026/v0/v00/train005/step006000/eval/task040/eval002 | complete | 0 / 0（阶段记录另见19报告，不能用此0作为无评估） |
| 77823d6fe972 | b1k2026__v0__v00__train005 / 6000 | Output/B1k2026/v0/v00/train005/step006000/eval/task040/eval001 | complete | 10 / 0 |
| 057f2aa69d70 | b1k2026__v0__v00__train005 / 4000 | Output/B1k2026/v0/v00/train005/step004000/eval/task040/eval001 | complete | 10 / 0 |
| a1eadc3edb32 | b1k2026__v0__v00__train005 / 2000 | Output/B1k2026/v0/v00/train005/step002000/eval/task040/eval001 | complete | 10 / 0 |
| aa3048f2f69f | b1k2026__v0__v00__train004 / 6000 | Output/B1k2026/v0/v00/train004/step006000/eval/task040/eval001 | complete | 10 / 0 |
| 9b74a2809c8f | b1k2026__v0__v00__train002 / 6000 | Output/B1k2026/v0/v00/train002/step006000/eval/task040/eval001 | complete | 10 / 0 |
| 9f7a14a5b521 | b1k2026__v0__v00__train002 / 4000 | Output/B1k2026/v0/v00/train002/step004000/eval/task040/eval001 | complete | 10 / 0 |
| a3cd77aba2bb | b1k2026__v0__v00__train002 / 2000 | Output/B1k2026/v0/v00/train002/step002000/eval/task040/eval001 | complete | 10 / 0 |
| 35dd9da32a61 | b1k2026__v0__v00__train001 / 6000 | Output/B1k2026/v0/v00/train001/step006000/eval/task040/eval002 | complete | 2 / 0 |
| 56ac5af61a60 | b1k2026__v0__v00__train001 / 6000 | Output/B1k2026/v0/v00/train001/step006000/eval/task040/eval001 | complete | 10 / 0 |
| f7518606c5f6 | b1k2026__v0__v00__train001 / 4000 | Output/B1k2026/v0/v00/train001/step004000/eval/task040/eval001 | complete | 10 / 0 |
| 90aaff8721b3 | b1k2026__v0__v00__train001 / 2000 | Output/B1k2026/v0/v00/train001/step002000/eval/task040/eval001 | complete | 10 / 0 |

旧eval002/003首观测失配，原始valid字段、视频和记录保留，但不计模型有效失败。eval004为修复后四阶段冒烟；eval005/006为已有各10单元初评，本次不启动、不追加、不暂停。完整任务与阶段诊断分开统计，运行中的结果仅作阶段快照。

交付前13:09补查：eval006于13:08:33正常complete、returncode=0、10/10有效0成功；eval005仍running、9/10有效0成功，合计19/20有效0成功。原进程自然完成，不是服务更新中断。保留前文带时间快照，不覆盖原始结果。

## 部署与页面验收

服务由 `memory-vla-web-8765.service` 安全重载到主进程1693074；重载前后 eval005/006 的 PID、启动标识和16份 `job.json` 摘要未变。JS、CSS、研究图谱及工程目录接口均实际返回200；图谱包含25项、47条归类、80条样式，工程目录包含25条记录。

Firefox实际截图（1600×1000）：

- [科研方案页](../../outputs/shared/diagnostics/research-graph-20261201-schemes.png)：90%，6个正式训练均有归属；无节点重叠、文字越界或异常连线。
- [Train005完整谱系](../../outputs/shared/diagnostics/research-graph-20261201-train005-lineage.png)：112%，训练分组带、3个Checkpoint、Task040和6个Eval；两个运行中Eval显示细绿边框。
- [工程实验方案页](../../outputs/shared/diagnostics/research-graph-20261201-engineering-schemes.png)：25条工程记录，缩放下限65%，文字在边框内。记录较多时通过聚焦或拖动画布查看，沿用原有UI。

三种展开按钮、科研/工程/全部分类按钮和目录联动均通过浏览器回归；五档视口1440、1024、768、390、320均保持SVG与画布对齐。运行 `python3 tests/experiment_management_browser.py` 全部通过；图谱与工程目录单元测试4项通过。页面验收只读，零真实写请求；图谱内容保存单独通过revision接口完成。

13:02:47只读复核原生阶段产物：eval005有效8/10、eval006有效9/10，均0成功、0无效，剩余3单元继续既定预算，不宣称全部完成。stage_diagnostics.json摘要分别为c27b991420852165a11ee9623682f504160c6bd9ce1f740aec4c7ae3177db7f7、b287e528760439df4d75df98c507a2f2c4d23b1f9087f125984bac0aeb7a0d56。此为带时间快照，不覆盖后续真实结果。
