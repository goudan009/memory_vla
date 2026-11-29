# 运行进度

> 当前动作：按用户确认安全暂停四卡正式run002并保留step1858完整checkpoint；准备两卡Batch64工程预检，正式新run尚未提交。
> 完成量：run002为1858/6000步后paused；检查点完整、worker退出；GPU0–2已释放，GPU3保留其他用户PI05作业。run001历史工程测试和评估保留；正式成功完成数仍为0。
> 下一步：扩展并测试8765 B1K-2026两卡DDP/严格恢复入口；预检候选run003__preflight001，GPU0/1，Batch=2×8×4=64，step50暂停恢复至100。只有速度门槛通过才做新正式run的preview/start。
> Agent Session：Codex root / 2026-11-28
> 机器：4090-WYH，本机GPU1（真实UUID见task.md）
> 代码版本：数据/请求f075360；首次启动修复57ebcb3；完整断点恢复接口修复6fe2660。
> 配置：docs/v1_2/task40-6000-proposal.json；run001原配置保持不变。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 身份与配置锁定 | 已完成 | b1k2026 / V0 / V0_0；test04 exp01 run001；Task40-only；用户授权查重分配 |
| Task40 数据物化 | 已完成 | 180训练/583195帧、20验证/64360帧，tasks=[40]；资源resource:3f17d7b73cf4c0d41e00；manifest SHA256 24d71f4d7ff2a8a5832e95598789a0dbc7f378aacecf6fe5e03c29c46d5217fc；原始数据不改 |
| Task40 真实训练 | 已完成 · 2/4步安全暂停 | 实际job v0_0__test04__exp01__run001；首次PID2999500初始化失败未更新，原始DeepSpeed错误保留。修复commit57ebcb3后工作台同run attempt2 PID3003023，Loss1.1937/1.1071，有限非零梯度，step2测到参数更新3.69e-5..8.60e-5；峰值35.88GiB。step2模型/optimizer/scheduler/RNG/cursor齐全，权重摘要d60948bf1b70c3ef51c6ea60afd5da352175c3481f4b485b047c141190e66683；worker已退出，GPU1回到原有6188MiB。recipe SHA256 126ae184563e0515d07979754eab93daa3a7785a25499b564a9badc06bf69295不变 |
| 同 run 严格恢复 | 已完成 | 首次恢复PID3005755因上游bool字段赋str失败，无额外更新；6fe2660修复并保存原错误和工程源码摘要。PID3023701恢复optimizer537项、累计step2、scheduler与数据游标2；继续step3/4，Loss1.0556/1.2040，两步均有非零梯度与参数更新，样本游标到4。19:03:37保存完成；工作台state=complete、step4、worker_alive=false。最终权重摘要20e6ea6d2a322f6ca6b3c1de028d21a2b5063e47c0d309b87f5aa4928d53e286，完整状态见checkpoint_index.json。26 passed/7 skipped、原生13 tests OK |
| Task40 自训练闭环 | 已完成 · 1/1有效回合 | job076b8962918c，19:08:43→19:46:15，returncode0；Task40 index0/instance301/seed0，GPU1、port8040、task_description、temporal ensemble、RTCoff。原生4857步，success=false/Q-score0；正式训练0步。输出evaluation/b1k2026/V_0_0/self_trained/v0_0__test04__exp01__run001__step000004__task40__instance00__attempt01 |
| 验收与归档 | 已完成 | 原生JSON529字节、MP4 25437478字节/4857帧/161.9s；完整解码通过，工作台GET四份产物均匹配。evaluator/策略/runner已退出、8040释放、GPU1回到6188MiB；report.md及training-acceptance-v031.json于e0756ea推送main，8765重载HTTP实测engineering_training_verified=true、正式训练false，3条原生job及6份JSON/视频保持一致；证据b1k2026-training-http-v031.json |

2026-11-29 两卡提速阶段（计划v006→v007）：

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| run002速度根因 | 已定位 | 8765 detail读取1858步：step>10中位9.647s，均值15.060s，>20s共217/1847；每个长步的rank0–3计时同步一致。只读SSH确认A100 GPU3被其他用户LeRobot/PI05作业持续100%利用（约19.3GiB），其余GPU空闲。run002完整step1858 checkpoint保持paused且未改动。 |
| 两卡入口与预检 | 已完成；工程目录已按授权清理 | 8765 B1K-2026入口显式支持2/4 rank动态nproc，正式run显式supersedes paused run002；新增fused AdamW选项及数据等待profile。100步预检job `v0_0__test04__exp01__run003__preflight001`，A100 GPU0/1，2×microbatch8×accum4=64；step50完整暂停，Workbench strict resume恢复至100；两rank RNG/游标/optimizer状态完整，worker退出。之后按Workbench `delete?preview=true, permanent=true` 精确清理其预检目录；原目录与权重不可恢复，工作台证据ZIP及strict-resume验收回执保留，仍可作为正式训练前置验收。 |
| 两卡速度验收 | 已通过 | step11–100共90测量步：median 1.2955s、mean 3.3532s、Batch64有效吞吐19.08 decisions/s、>20s 3/90（3.33%）、显存峰值40.45GiB/卡。三次长步（step33/51/67）数据等待约51–55s，对应按需读/解码视频分片；step51另包含恢复后首批数据装载。门槛全部通过。 |
| 正式两卡训练 | 被工作台Agent回执保护阻塞，未启动 | 首次start在代码同步摘要过期时返回`B1K-2026 code changed; synchronize and preview again`，但handler先写入了`outputs/workbench_agent_bindings/v0_0__test04__exp01__run003.json`的`submission_pending`。随后已确认A100 jobs无正式run003、正式输出目录未建；重新同步后正式preview再次通过，但工作台在第二次start因该pending回执拒绝重复提交（`该 Agent run 已有提交记录`）。按`docs/workbench/resource_management.md`，pending须人工核对后处理；未手改/删除回执、未更换run ID或绕过Agent绑定。run002仍paused/1858，预检run003__preflight001 complete/100，GPU3 LeRobot保留；无正式训练或新评估在运行。待人工按工作台受支持流程核对并处理pending后，使用相同run/config/plan重新提交。 |

19:15更新：Task40 index0解析为官方instance301，seed0，原生timeout4856；场景导入完成，1个policy instance已加载，WebSocket health和connection通过，视频make_microwave_popcorn_301_0.mp4已写入。继续等待原生终态；下次检查不超过1分钟。训练证据ZIP已通过工作台导出，SHA256 c8896f832c699d636eb55a911c6111672bc23814a8dd0555febd5e6a2426becc。后端能力读取器及相关回归40 passed/7 skipped，commit be9f5ed已推送main；尚未创建真实闭环验收证据，能力不会提前标记通过。

19:31巡检：继续现有job076b8962918c，未重复提交。runner=ready（策略就绪、evaluator仍运行），原生JSON尚未生成，视频已增长至11534384字节；无新增异常。已整理report.md草稿，仍明确标为RUNNING，等待实际终态/可播放视频/资源退出后封存。git fetch确认本地main与origin/main一致。下次巡检不超过1分钟；不更改原生4856步终止条件、权重、实例或回合预算。

2026-11-29 00:06复查正式run准备：8765及A100在线；A100 GPU0–2各32–35MiB，GPU3占19391MiB/81920MiB且利用率约99%，原LeRobot作业保留。N1.7下载配方`b1k2026-n17-a100-task40-training-base`仍绑定直接HF下载，A100状态返回`LocalEntryNotFoundError`；当前资源管理没有4090→A100文件传输配方，禁止绕过工作台手工rsync。A100 `/nvme3` 空余约921GB；N1.7目标权重尚未出现。8765 `registered_model_versions.V_0_0.launch_ready=false`、`formal_training_available=false`；只提供本机工程训练链路。run001既有且完成，run002未创建。故本轮未preview/提交训练，也未改动既有作业、checkpoint或结果。

2026-11-29用户新增三项要求：发现其他机器已有相同摘要的N1.7资源时先受控复用/传输，不重复下载；B1K-2026接入4×A100及完整公开训练参数；工程测试不计正式训练序号，正式链路首次完成记为正式训练#1。已建立计划v003及接续v004。run001测试训练和关联评估尚保留；保护清理入口已实现，待四卡验收后精确回收。历史ID不复用，正式#1候选run002。

2026-11-29 00:57资源及适配进展（4090发起、A100执行）：

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 跨设备资源去重核查 | 已完成 | 4090已有通用N1.7/Cosmos/固定源码和兼容环境；A100旧raw只含Task0/7/16/21/92，不含Task40。不重复联网下载 |
| 复用或受控跨设备传输 | 已完成 | Workbench传输：N1.7 job99b3fe26a1a8543e69e7，28文件6927377348字节；固定源码2419817eb72991add39c，恢复Git软链接/空gitlink后的校验配方2a128839ca181cc4d17f；Cosmos d2b05a83400ce1ffef13，16文件4889658326字节；环境6630248402d752ca0ee7，40152文件15668975532字节；Task0/40 b98c88f79f55c7d686c3，435文件4880419027字节。全部逐文件校验完成 |
| B1K-2026四卡正式入口与参数 | 待真实验收 | 同/api/training显式benchmark=b1k2026、device=a100。独立b1k2026_live+启动源码快照；上游DDP、torchcodec、4×4×8=128、workers0、scheduler6000、定期保存2000；工程stop4/pause2。环境真实py3.10/torch2.7.1cu128/torchcodec0.4.0、4CUDA设备及离线Qwen3VLProcessor加载通过 |
| 参数配置及工作台预检 | 进行中 | Task40切分worker2963079生成统计；原缺文件失败的专属切分目录经resource trash回收，token b9e5863c632546318a773e7986a69060，可恢复。新目录同路径重新分配；未动旧raw及其他实验 |
| 真实四rank更新和严格恢复 | 待开始 | 候选v0_0__test04__exp01__run002__preflight001，计划v004/multi_rank_acceptance；尚未提交训练 |
| 工程测试归档与清理预览 | 待开始 | run001及其原生Task40一回合均保留。共享工作区另有PID3199005正在git add training/，不打断、不在其读目录时移动测试权重 |
| V0_0 Task40首个正式训练 | 待开始 | 正式训练计数0。必须四rank恢复通过后才提交正式#1；LeRobot GPU3约19GiB及V2.1暂停step5000继续保留 |

代码8b7e755、共享UI合并b9ea627及计划引用修复2c08526已推送GitHub main。训练能力不因代码/CPU测试通过而标为正式可用。

2026-11-29 01:01：Task40 A100数据切分完成，manifest摘要2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786。计划v002/v003/v004此前节点下划线不符合现有校验器，已改短横线引用并修正v002主线直接依赖；四份计划全部校验通过，未绕过Agent绑定。工作台preview通过后start一次，真实job `v0_0__test04__exp01__run002__preflight001`，torchrun PID3061207、ranks PID3061725–3061728；四张GPU已出现对应进程。源码快照a7342a3acf3e34e1badea39583890712468ea9f196392c9ca7527af4a6afb433，4×4×8=128；模型与数据加载完成，尚未完成optimizer更新，正式计数0。CPU回归42 passed。原LeRobot PID1425459继续运行；下一次巡检不超过1分钟。

2026-11-29 01:12 四卡验收与正式提交：

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 真实四rank更新和严格恢复 | 已完成 | preflight001 step2安全暂停并释放资源，Workbench同run恢复PID3123551；四rank各537个optimizer state、step/scheduler=2、cursor64，继续至step4/cursor128（合计512）。step2–4各rank均有非零参数变化，峰值allocated41.93GiB，普通步9.57–10.05秒。checkpoint摘要dff8665e9449d99924ae303b4e10f3b42eae6030a29911c3f58aaa00a1c47535；恢复证明pause_resume_proof.md；证据ZIP摘要b87edb4fef1012c7e9e267424251817ea715c23365252c17445ea55c25607808 |
| 工程测试归档与清理预览 | 已完成 · 文件待回收 | run001工程证据ZIP摘要c8896f832c699d636eb55a911c6111672bc23814a8dd0555febd5e6a2426becc。保护preview真实返回test output still open in active process3199005；其git add training/正读旧checkpoint-4。未移动或删除文件，不打断读者；工程测试默认隐藏且不计正式次数。新增计划v005使安全文件回收与正式训练并行 |
| 旧工程产物受保护回收 | 等待读者退出 | 精确目标仍为本机run001训练树及其关联eval076b8962918c。回收后保留审计及可恢复路径；当前未删除任何旧实验产物 |
| 首个正式训练预览 | 已完成 | v005/train绑定、同配方preflight摘要a09a40c52ed47f72d14af0444e1790ae54083742ad42eafb9e188f3b098e7801、四GPU容量及底座/训练状态逐文件校验通过；request configs/a100-four-gpu-formal.json |
| V0_0 Task40首个正式训练 | 已提交 · 初始化中 | job v0_0__test04__exp01__run002，torchrun PID3207921；receipt outputs/workbench_agent_bindings/v0_0__test04__exp01__run002.json= submitted。A100输出training/b1k2026/run002全名；源码快照86967ed3a88ae4140b87d59044528430afe1414b45d055586d2267668fb1ae79，recipe8c1fa4e1c57ea76af4537ffc1c54df6fef477ff5c020602a3ebb91ce526b0add。6000步、每2000保存、4×4×8=128；从通用官方权重独立初始化，不继承工程step4。正式完成计数0 |
| 正式训练报告 | 待开始 | 尚未完成6000步，不标记正式训练#1已完成；未追加仿真预算 |

回归：42项相关CPU测试通过；新增清理保护和路由/四卡配置13项通过。共享页面浏览器回归通过；真实8765页面已读到完整N1.7模板，JS无错误。main已推送7451058；保留其他会话的共享前端修改与Git暂存区。长训练后续巡检不超过30分钟。

01:17正式作业巡检：Workbench状态running，optimizer step20/6000；step20 loss=1.0729（step10=1.0799），grad_norm=0.1795，四rank记录一致的非零参数更新；普通step约9.4–9.8秒。峰值allocated约41.93GiB，显存各卡44821MiB，GPU3含LeRobot约64177MiB，四卡100%利用率，/nvme3仍余767GiB。step1零更新属于LR warmup预期。正式已提交不等于完成，正式完成计数仍0。旧run001 reader PID3199005仍打开checkpoint-4权重，回收preview继续禁止移动。

2026-11-29两卡提速计划：用户确认run002保留暂停、从N1.7通用底座另开新run，允许Agent选择适当Batch，要求以真实预检保证速度有改善并在未改善时先定位。run002最终暂停于step1858，checkpoint摘要`d829236f74accd8d7cfb20f8cd504f8f3325e39e954b8cf88a2f94585afa982e`，world_size4完整状态含optimizer/scheduler及rank0–3 RNG/cursor，Workbench `state=paused`、worker退出。当前GPU0/1/2显存空闲；GPU3仅旧PI05单卡作业占用约19GiB。新计划v006锁定GPU0/1、有效Batch64（2×8×4）、先100步两卡strict-resume preflight；目标≥12 decisions/s、去warmup与暂停耗时后的step中位≤6秒、>20秒长步≤5%、峰值≤70GiB/卡。未经速度验收不启动正式训练。
