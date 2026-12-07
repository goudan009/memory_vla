# Progress

### v100 — 2026-12-06 14:31：Train021最终20k十态完成并释放

真实训练complete/20000、worker_alive=false，双rank2110054/2110055退出；完整step020000/checkpoint SHA467be1717142b4b468fe85065c1146022a6c839565f74e5f222e34deeb93c6a2，模型/Adam/scheduler/双rank RNG/游标正式发布。13:43–14:28连续完成三波六job：c6ca0e819d1c、84e506b285ef、49eb38a3dafb、0c72f5b1d3a9、960ac0f3bf30、0f40e7c54a44；十不同认证来源各一次，10有效、0成功、10阶段超时、0 invalid。逐项核对与V0.1同20k原state_ref/seed/预算/语言/RTC/阶段源码相同，TE on/官方FOV不变。两4090前八态各双环境，尾8183/8185各单环境保留原seed42。全部实际动作有限23维，backend_error0。

十MP4真实HTTP GET Range206/1024bytes和全片FFmpeg decode exit0；真实API及现有前端adapter确认显式v00-train021-20k-tenstate-v100为1组/10回合/10视频/complete。视频待人工核查，无浏览器或VLM验收。V0.1同20k亦0/10，双方6/12k亦0/10；只报告成功计数无优势，不推断行为一致或失败因果。

无active/queued/paused消费者后，专用GPU2:5585/PID3216525/start_ticks1487518517正式stop一次HTTP202；随后宿主核实PID退出、端口connect_ex111、GPU2 used32/free81120MiB，双4090约598/42MiB。无新训练/恢复/Agent/网络或工作台代码改动、无复制删除权重，Git只读未提交。逐回合视频入口workflow/paired-tenstate-v100-report.md，结构化summary/receipt同v100；本次已授权最终评估全部完成，无新增待派任务。

### v100 — 2026-12-06 13:43：Train021最终20k评估接续

科研rg-v00-stage/rg-v00-paired-v01，沿plan-v099批准的20k后续，新增plan-v100。真实训练complete/20000、双rank2110054/2110055均退出；step020000三模型分片、Adam/scheduler、双rank RNG/游标完整正式发布，SHA467be1717142b4b468fe85065c1146022a6c839565f74e5f222e34deeb93c6a2，native model index无geometry/adapter。去重无20k评估或active消费者；GPU2空闲、双4090均>32GiB余量，录像盘约1.49TiB，无权重复制/删除。

正式inference preview/start已提交一次，GPU2:5585 PID3216525/start_ticks1487518517，冻结源码22893e22…与v099一致，health200；原十态/seed/预算/语言/TE on RTC off/官方FOV不变。显式逻辑批次workflow/train021-20k-tenstate-v100.json，六部分三波，尾8183/8185原seed42各单环境。提交后以真实job回执更新，不把后续待执行称排队；连续完成10态和视频验收后关闭专用服务。无新训练/Agent/代码修改，Git只读未提交。

### v098 — 2026-12-06 07:00：4k及6k两批十态全部完成

4k与6k分别10有效/0成功/10失败/0 invalid，均stage_timeout；12个真实job complete，20个MP4真实GET Range206/1024bytes、全片FFmpeg decode exit0。各自显式逻辑组1组/10回合/10视频，现有前端真实API验收，无浏览器验收。完整逐回合视频与对照见workflow/paired-tenstate-v098-report.md，结构化train021-4k-summary-v098.json及train021-6k-summary-v098.json。待人工视频复核，未做VLM；同6k V0.0/V0.1均0/10，无成功计数优势证据，4k/12k/20k步数不同，不作因果归因。

两批推理分别正式stop202，最终PID2359513/2454060均退出，5585 connect_ex111，GPU2 used32/free81120MiB。无活跃评估消费者，未强杀/改训练。06:59:52只读Train021 8974/20000 running、worker2110054 alive、GPU0/1原进程，训练保持。无新训练/Agent/源码或网络/架构改动，无权重复制删除；Git只读未提交。授权的4k与就绪6k接续已完整执行，无遗留未提交态。

### v098 — 2026-12-06 05:15：Train021 4k同十态接续

06:44 6k第二波complete，累计8有效0成功0 invalid，750/842/858/616步均stage_timeout，八MP4 Range206+全片decode exit0。尾轮preview200/start202：8183 GPU0 job141ed0b14dee/launcher1106254，8185 GPU1 jobe4bf43139c2b/launcher1106340，各原seed42及602/1102预算。十态全部已提交，等待尾两态终局，不冒称完成。

06:28 6k首波4有效0成功0 invalid，954/484/686/970步均stage_timeout，四MP4 Range206/1024bytes+全片decode exit0。首请求0.1674–0.7572秒，真实model_action全23维有限、backend_error=0。第二波preview200/start202：GPU0 jobf0eb1c3ae46f/launcher1094084（8190/8187）；GPU1 jobf7dba694c555/launcher1094288（8191/8192），原units/语言/source逐项一致。累计8态已提交、尾2态未排队，持续接续，不退出闲置。

06:11接续6k已实启：GPU2:5585 PID2454060/start_ticks1484808244，health200、原生V_0_0无geometry runtime；第一次切换preview400未带响应体、未发start，后续正式preview200/start202正常，未改源码或门禁。6k首波GPU0 job0c9dfc38c288/launcher1083515（8182/8188），GPU1 job5efb9088ddcf/launcher1083665（8181/8186），原unit/state_ref/seed/budget/语言/stage source逐项与V0.1 6k相等。4态已提交，后6态pending未排队；独立workflow/train021-6k-tenstate-v098.json逻辑批次，不混4k。

06:08 4k十态全部complete：10有效0成功10失败0 invalid、均stage_timeout；十MP4 Range206/1024bytes、全片FFmpeg decode exit0。真实前端API聚合1组/10回合/10视频/complete，未浏览器验收；结构化workflow/train021-4k-summary-v098.json。4k与V0.1 6/12/20k均0/10但不同步数，不直接归因几何效果，待人工视频复核。正式stop202后SSH确认PID2359513消失、5585 connect_ex111、GPU2 used32/free81120MiB。6k再次去重无eval，完整SHA458e9338…8b165454；开始正式原生6k preview/start，未冒称已运行。Train021 7037步running/worker2110054 alive，GPU0/1原进程不动。

05:52第二波四态complete，累计8有效0成功0 invalid，750/842/858/616步均stage_timeout；八MP4 Range206/1024bytes且全片decode exit0。尾轮8183 GPU0 job8a005491bf76/launcher1073312（首start HTTP60s超时，随后jobs/真实目录对账确认已提交，未重发）；8185 GPU1 job04e20fa24b72/launcher1074856 start202，各原seed42与602/1102预算。十态全部已提交。6k只读确认完整：SHA458e933854199d9335542362103bbeeddc5784fb4ab6e47b9bdbddcb8b165454，complete=true/optimizer6000/full_state=true/parameter_update_verified=true，无geometry tensor，后续待4k完成去重切换。

05:33首波四态complete，4有效0成功0 invalid，均stage_timeout，954/484/686/970步；四MP4 Range206/1024bytes且全片decode exit0。第二波preview200/start202：GPU0 joba3dd4b29c602/launcher1062694（8190/8187）；GPU1 jobc6e56825cd9b/launcher1062835（8191/8192），原units/语言/source逐项配对。累计8态已提交，尾两态pending未排队，继续本轮接续。Train021实测5872步running、worker_alive；6k尚未登记，等待完整发布后接续，不中断4k或训练。

05:27首波四环境真实恢复成功、已执行模型控制，246–272步；首请求0.1788–0.8532秒，所有已记录model_action均23维有限值、backend_error=0。实际sim PID1052103/1052104/1052250/1052251；首回合为正式十态之一，不另开冒烟。尚无有效终局，持续接余六态。

05:17正式推理start202，PID2359513/start_ticks1484480184，GPU2:5585 ready、health200。原生V_0_0、model index中geometry/spatial键0；complete=true/optimizer_step4000/parameter_update_verified=true。首波preview200/start202：4090 GPU0 job8d0658d9f084/launcher1052101（8182/8188），GPU1 jobac5d67d94cf6/launcher1052249（8181/8186）。原unit/state_ref/seed/budget/语言与v097逐项相等，阶段执行source_sha也相等。当前4态已提交、6态pending未排队，无有效终局；本轮持续接续。真实graph revision65确认Train021已绑定rg-v00-paired-v01，不改他人图谱内容。

科研rg-v00-stage/rg-v00-paired-v01；用户05:12明确授权4k十态及完整6k就绪后接续。正式去重：无Train021评估/活动推理。Train021原worker2110054/GPU0,1保持running，5141/20000。4k已正式登记，full_training_state=true，SHA9b348789f990a51637ac9cdf8e982c7352ac2953290b7e5e8a8aad9c10fba996，三模型片/Adam/scheduler/双rank RNG/cursor齐全；A100 nvme3余112937897984bytes，本机录像卷余1639147188224bytes。GPU2 used32MiB，4090 used598/42MiB，均满足启动余量。正式推理preview200确认V_0_0/原生23维/TE on RTC off，无kinematic runtime；原十态配对清单workflow/train021-4k-tenstate-v098.json，plan-v098.json。尚无评估终局，后续状态按真实job更新。Git只读未提交。

### v096 — 2026-12-06 02:34：迁移完成，Train021真实预检启动

archive完成：Train004/005各2k/4k/6k六份完整checkpoint，150文件，
153288506455字节（142.761GiB）已迁往A100 `/nvme2/memory_vla_checkpoint_archive/`。
全部逐文件大小/SHA256、完整恢复复制试验、原子发布和索引列读通过后才清源。
第五份清源前因一个短暂不可检查进程安全中止；源/归档均保留，进程退出后通过
新增受控finish入口重新完整核验两份才清源，无跳过消费者检查。
最终`/nvme3`可用176697753600字节（164.56GiB），所有归档回执已复制到
`outputs/storage-baseline-v096/Output/.../checkpoint_archive.json`；唯一权重可按索引恢复。

paired-entry补充修复：发现目录清理后分配器错误返回历史Train003，提交保护拒绝，
无该号新作业或覆盖。核对真实提交回执001–020（含010–020工程预留），同步轻量
真实历史索引，分配器及slot检查纳入历史，真实工作台返回新Train021。
最终回归56 passed/1 skipped（需pinned native环境）/19 subtests passed；
受控finish的5项测试全部通过。保留原有本地扩展，未重启任何服务。

paired-preflight已实际提交 `b1k2026__v0__v00__train021__preflight001`，
GPU0/1；supervisor PID2067950，worker launcher PID2067995，初始starting/step0。
冻结源码`22893e222c246b1ed4383dbf5320133f8b0f9ac3d00c38a541e0ed90a23b6341`，
plan-v096/paired-preflight，研究图工程绑定revision64。
预检仍待真实2→4步恢复及held-out报告；正式训练尚未启动。
v095的GPU2:5585/PID2003975及原快照e451f826…保持原状。

### v096 — 2026-12-06：存储迁移与严格配对入口进行中

现有工程会话 d2471469-9fd5-4b0c-a533-52af65e92d33 独立负责，不新建Agent。
已完成inventory：A100实际第二盘 `/nvme2`、设备`/dev/nvme2n1p1`、ext4 rw、
3.5T/初始约3.3T可用，uid1002可写；`/nvme3`初始仅21.81GiB。
真实active状态无重复工程/Dot任务。GPU0/1空闲，唯一计算进程为同账号GPU2
推理PID2003975/5585，保持v095原快照及服务。

archive进行中：固定六份完整checkpoint共153288506455字节；Train004的
2k/4k/6k已完成逐文件校验、完整恢复复制验证、原子发布与源清理，约71.4GiB。
Train005继续；原step下`checkpoint_archive.json`可定位/读取/恢复。
第二盘保存独立受控恢复工具，不以软链接破坏canonical检查。

paired-entry已通过真实工作台preview（尚未start）：显式配对marker只接通
冻结V0.1的constant1e-5/warmup0/20k和4,6,12,20k保存；真实reference job、
data manifest和stage binding逐一相等，唯一科学差异为移除geometry/adapter。
保留v090/v092/v094扩展；不改正在使用的快照、不重启服务。
回归初次44 passed/1 skipped，最终validation入口补充后针对性19 passed、
16 subtests passed。配对预检及正式训练尚未启动；后续必须真实保存恢复与held-out验收。

### v087 — 2026-12-05 00:26：离线processor已修复，真实inputs新兼容错误

offline-sync/cache-overlay完成：固定c3d2300a505c9acce128d1275fbfaf156e9e8e8b，两文件Git blob一致，隔离13 passed/2.49s。正式sync发布127文件immutable snapshot42e29632de0a7101a1c5904dd3df07b1c5d63bb65d51b318f5d96e9b68c4c2c5，不覆盖live、不reload；A100新overlay geometry-v087-native-c3d2300物化10文件通过。实际Cosmos refs/main及snapshot均9ce19a195e423419c349abfc86fd07178b230561，关键cache文件大小/SHA核对，原生processor/tokenizer成功加载，不再model_info、无下载/配置变更。

real-inputs一次实际重跑退出1，前进至validate_kinematic_geometry.py:135：AttributeError: 'ReplayCompose' object has no attribute 'set_random_seed'。安装版Albumentations1.4.18/Transformers4.57.3，ReplayCompose实际类/API/源代码行已核对并交云端；不改库/网络、不删除随机一致性检查、不盲重试。原生失败receipt A100 outputs/geometry-v087-inputs-c3d2300/receipt.json，SHAac7c6e2c462b093051b3a04b284dd420c1e4255c0893523186d0a14c7a420d04；尚无真实grid/token/rays/BF16动作/梯度/重载，model及正式20k未启动，不能报job/PID/首步/实测ETA。

historical-calibration独立推进：缓存官方replay_obs.py:104–121直接配置head720/wrists480及head aperture40；data_wrapper.py:512覆盖原1080采集设置，是回放重新渲染，所查路径没有1080RGB resize/crop。实际三视频ffprobe720/480/480、HEVC/30fps。官方LeRobot wrapper:320–335会写K与git_hash，但现发布/train info均无；缓存aggregate.py目标meta新建不复制这些字段，是可能丢失路径而非此发布历史的证明。historical_dataset_calibration_verified=false保持，不猜K、不改manifest。

资源真实GPU0他人PID2438073/8702MiB，所以四卡条件不满足，0/1未动；2/3空闲free81120/81117MiB，未来仅2/3且batch64。工作台无active训练，V0.1身份仍由云端接通，未撞旧preview。正式v083 transfer1129e6369e5ec5482ad1仍complete，直接复用；不重复008评估、不启动仿真/新训练/Agent。精确命令/栈/API/cache哈希和Dot接续见[回执](workflow/geometry-acceptance-v087.md)。Git只读未提交。

### v086 — 2026-12-04 22:18：工程部署/正式传输通过，真实inputs失败，未启动V0.1

工程rg-eng-eval/rg-eng-stage，用户正式20k授权已记录task及plan-v086；固定cloud e3910b9509a8baa9c405daa2f1fec3de16094a08。新8项、几何18项通过；保留本地扩展后兼容集129 passed/4 skipped，部署后重点55 passed（有重叠，不求和）。管理进程在无活动消费者时安全reload一次至PID313218；正式source sync完成126文件，A100 immutable snapshot b7299a3cbf1b21cac13dfa1c9800c5787d09f17444b6475e21c2b9faa897b2fa，legacy live未覆盖。两端固定overlay物化10文件，未修改canonical upstream/架构。

artifact-transfer实际complete：recipe artifact-93a57250ac2dff277e971e07，job1129e6369e5ec5482ad1，11文件/131574293 bytes全部SHA通过，目标outputs/artifact-93a57250ac2dff277e971e07。portable manifest仅三条路径改为包内相对路径，重新assets passed；manifest SHA d5e06dfcf29bfb7c0adf7ef966710375354b3ac9c62ef320b13ca33610b72f5e。

real-assets-inputs真实CPU执行退出1：validate_kinematic_geometry.py:89加载原12k processor时，transformers tokenization_utils_base.py:2432/2438在local_files_only下仍调用hub model_info(nvidia/Cosmos-Reason2-2B)，触发OfflineModeIsEnabled。失败receipt保存在A100 outputs/geometry-v086-inputs-e391/receipt.json，SHA1d5740b296b5e59717dd5a87d5edc1f2e418580c980a446f0efa1f55bf80d608。尚无真实grid/token/rays/编码一致性、BF16动作、梯度或重载数值，不用18项合成测试冒充通过，未盲重试/改processor。

独立只读原始HDF5核对到1080×1080采集sensor config、OmniGibson版本4788e6d；仍缺编码720/480训练视频的历史K来源，historical_dataset_calibration_verified=false不改。正式API model_versions={}、formal_training_available=false；train/run_identity.py无V_0_1，identity.py与training/workbench.py仍固定v00。云端缺口及精确行已写[回执](workflow/geometry-acceptance-v086.md)。real-model/formal-training未执行，无job/首步/实测ETA；GPU3实测used36/free81117MiB，GPU2used32/free81120MiB，仅GPU0他人作业保持。A100剩153GiB，不删权重。00820k十态/5584沿已完成状态，不重复评估。Git只读未提交。

### v085完结 — 2026-12-04 21:50：十态归档、5584已正式释放

统一批次train008-20k-tenstate-v085：10不同原认证held-out状态，10有效/1成功/9失败/0无效；仅8187成功511步，12k同态207步，12k总计1/10。原state/seed/预算/语言/TE on RTC off逐一核对，十段视频最终HTTP206，待用户人工核查。全部六job complete/returncode0，无前四态重复。新续接四job为75dd8e6f6771、4ce307fa2515、0237c8ce6d67、4de9b644b63b。

最后两态8183/8185均seed42，受现有dual固定42/43及同GPU独立eval门禁约束，两卡各单环境收尾；未改科学协议/未绕门禁。正式stop5584 HTTP202（21:50:00），API stopped、PID2794148退出、端口无监听，GPU2显存6777→32MiB/free81120MiB，GPU3保持36MiB。008仍paused20000，无新训练/新部署/代码改动。详见[统一结果与逐回合视频](workflow/train008-20k-results-v085.md)、[原生汇总](workflow/train008-20k-summary-v085.json)。.git只读未提交。

### v085续接 — 2026-12-04 21:36：十态已全部提交，八态已归档

eval003/job75dd8e6f6771、eval004/job4ce307fa2515均complete/returncode0；新增四态8190/8187/8191/8192有效，8187成功511步，其余750/858/616步stage_timeout。根批次累计8有效、1成功、0无效。

GPU0释放后正式preview200/start202补8183/seed42/budget602：eval005/job0237c8ce6d67、主PID294943/native294952；GPU1释放后补8185/seed42/budget1102：eval006/job4de9b644b63b、主PID296379/native296385。两卡各单环境收尾，保留原seed；同卡独立eval门禁和dual固定42/43不支持将两个seed42合并，不改协议/不重复来源凑数。最后两态初始化中，暂估21:47–21:51；继续至原生结果、视频归档和正式关闭5584。未部署新代码，008保持paused20000。

### v085续接 — 2026-12-04 21:23：已补交四态，继续完成六态与释放

沿原科研方案rg-v00-stage-bag，无代码同步/新部署/新训练。首两job已complete，原生stage_diagnostics共4有效、0成功、0无效，steps954/484/686/970均stage_timeout；视频存在。5584仍ready/PID2794148/同20k SHA。宿主两4090无compute进程、空余47889/48467MiB。

正式preview/start实际新job：GPU0双环境 `75dd8e6f6771`/PID285236/native285246、285251（8190/8187）；GPU1双环境 `4ce307fa2515`/PID285386/native285402、285401（8191/8192）。输出step020000/task040/eval003、004。原seed42/43、预算750/842及858/616、认证state、原语言/TE on/RTC off不变。约21:21启动，按首波约15分钟暂估21:36前后完成；最后8183/8185仍待资源，均保留seed42。

现有stage dual强制seed42/43，无逐环境seed字段；同卡两个独立eval被正式门禁拒绝（静态核对，无实际撞门禁）。因此最后两态必要时两卡各单环境，保留配对条件，不重复状态凑四环境。本轮持续至十态统计/视频归档并正式关闭5584，除非有其他真实消费者。Dot可读同一v085回执。

## v085 — 2026-12-04 18:31：00820k十态首四环境实际运行

用户授权正式关闭旧12k5583并切换20k。旧PID206403已退出；新服务A100 GPU2:5584/PID2794148 ready，权重SHA `606857b61e776b3b40c44f0aec76219f764528f4eeb2ed90a2cc80c6c3f98e6e`。正式sync202/245files/digest378e3fec…；执行顺序有失误：stop客户端超时尚未完成时提前sync，实际sync18:24:20、stop18:25完成，已如实向用户说明，无当时评估消费者或活动训练源码变更。

正式preview/start后：GPU0双环境job `18c95e25cc3e`/主PID219994/native220003、220007，8182/8188；GPU1双环境job `7a570e163462`/主PID222305/native222317、222318，8181/8186。对应step020000/eval/task040/eval001、eval002。18:31均running/OmniGibson初始化，尚无首个有效回合，吞吐与可靠ETA待真实控制段；不将null视为失败。原12k认证物理state/seed/预算/语言/TE on RTC off已核对。

统一逻辑批次 `train008-20k-tenstate-v085`，已提交预算4/10；剩余6态prepared未入队，Dot同会话在当前环境完成后沿保存请求preview/start、去重续批。全部消费者结束后正式关闭本批5584，目前四环境及续批有依赖故保留。008保持paused20000，无新训练/网络/工作台代码修改。详情[执行回执](workflow/train008-20k-receipt-v085.md)、[逻辑批次](workflow/train008-20k-tenstate-v085.json)。.git只读未提交。

## v084 — 2026-12-04 16:55：008完整暂停20k，十态待共享部署切换确认

科研rg-v00-stage/rg-v00-stage-bag。工作台及A100确认paused/20000，PID2070782已退出，stop_after_step=20000、原预算24000不变，GPU3已释放至36MiB。日志正常保存退出，实际LR1e-5/有效batch64；step020000/checkpoint SHA `606857b61e776b3b40c44f0aec76219f764528f4eeb2ed90a2cc80c6c3f98e6e`。三模型分片存在，Adam/scheduler/RNG/trainer/data cursor五文件实算SHA匹配manifest；未额外重扫模型分片SHA。cursor epoch0/shard1267/offset626/samples1280000，不自动续训。

逐一核对12k原job/stage_plan与records：十不同来源/物理state 8182/8188/8181/8186/8183/8190/8187/8185/8191/8192，对应seed42/43/42/43/42/42/43/42/42/43；state/bundle/seed全部匹配，原语言、TE on/RTC off相同。8187旧预登记预算null已由原eval006/job.json查实842步，不能用其成功实际207步代替预算。只预登记，不重复请求不支持多来源的自动依赖接口。

正式入口仍受共享部署门禁阻塞：当前local digest bc94222a…（本次写计划前）与远端live 20d57ceb…不同。sync参数仅enabled/once/if_changed，目标固定deployments/b1k2026_live；推理start无部署覆盖字段，训练snapshot不是推理隔离入口。5583/PID206403仍ready/12k/GPU2 used6777MiB，server.py从该live执行。无active launch消费者、无5583 pipeline记录、无已建立5583 TCP连接；008无auto依赖。按用户明确边界未stop/sync/start、未重复preview；**20k未提交、无新job/PID/首回合/ETA**。4090容量足够不能代替安全入口通过。

待用户确认的最小步骤：刷新5583身份/消费者→正式stop5583→一次正式sync并核验digest→GPU2独立5584正式preview/start20k→如需保留12k服务，按原权重/配置正式重建5583→每张可用4090双环境分批十态、统一逻辑汇总。原12k权重/配置可保留，当前没有标准一键旧live源码回滚入口，不承诺重建服务源码字节等同旧进程；完全不动live则需云端提供正式推理隔离入口，本地不改代码绕过。

V0.1只读：九个正式传输配方仍无本次capture/隔离验收或原008 processor/statistics适用配方；本机train001 processor不能冒充原008统计，完整inputs未执行，历史训练K保持未证实。无传输、无新GPU作业。plan-v084及workflow/train008-20k-receipt-v084.json已落盘；.git只读，未提交/未改权限/未建分支。

## v083 — 2026-12-04 16:36 真实采集/assets/FK完成，完整inputs待受控传输

工程rg-eng-eval/rg-eng-stage、单现有Agent。固定cloud34a48873隔离同步；py_compile退出0、新2测试通过、本地路由7tests+6subtests通过，v08218项CPU/overlay复用。本地仅合并几何入口，保留heldout_exact与多来源扩展；按锁/独立worker规范仅安全reload管理服务一次，未动远端live/008/5583。

实际job `20261204-160551-562a6539`（4090 GPU0）complete/893.46s；worker155159、native155175和162306，各exit0/pass、0控制动作。认证8180恢复观测float32[61]+三uint8[224,224,4]、实测K、robot-only USD与22关节/controller证据已保存。serving224 fx181.376508；独立官方replay测head720 fx306.000009、双腕480 fx388.663945。head不可按224比例外推；历史编码训练K仍false/未证实。

实际assets命令exit0/passed；同源SHA匹配Train008 parquet的8000/1943、8001/2463、8002/1985真实状态作唯一轻量FK检查，三相机最大误差1.3563e-6m/0.012772deg，唯一通过base_from_camera/xyzw/diag(1,-1,-1,1)。完整三路grid/token/rays、编码相等与模型梯度/全积分/重载 **未验收**：A100有原job/12k processor，4090有新采集/USD，九个正式传输配方均不覆盖这批隔离验收；不旁路复制、不伪造manifest或历史K。正式传输及历史K就绪后CPU inputs估10–20min，尚无后台inputs/model作业。

16:31左右只读008 running19790、PID2070782/worker_alive=true/GPU3、stop_after_step20000；5583仍GPU2/PID206403。未新增模型进程或正式20k训练、未干预其他作业。回执与Dot交接：[geometry-acceptance-v083.md](workflow/geometry-acceptance-v083.md)，持久manifest/assets副本同目录。Git只读/LFS状态命令试写失败，未提交、不改权限。

## v079 — 2026-12-04 11:16 实际恢复与20k停止登记

### 首次真实更新验收（远端11:19:17）

随后同PID继续到14026；25个恢复后常规更新mean3.476s、median2.434s，20k请求仍20000。按短窗均值剩余约5.77h+保存，暂估北京时间17时前后完成（非保证，后续分片等待/保存会影响）。

008已running14013（14000→14003→14013），worker_alive=true/PID2070782/GPU3；lr_used1e-5、8micro×8accum=64。cursor由896000样本推进896832，shard887/offset320→shard888/offset147；只有1条resume事件，无重复worker。20k暂停请求仍在，API jobs确认stop_after_step20000、max_steps24000（仅保留原配方预算）。CUDA峰值36921530368bytes。末步2.434s，首12步均值4.599s含分片等待；暂估剩余4–8h+保存，初期样本少，不伪报稳定ETA。回执workflow/train008-resume-stop20k-v079.json。GPU2:5583与其他GPU任务未改动，未重跑CPU/8000拒绝/无意义评估。新候选未开训。

> 已执行：标准严格resume同run，旧24k配方不变；新worker PID2070782，GPU3，从14k完整状态恢复。当前加载模型/optimizer，首次更新待核对。标准stop回执与远端pause.request已确认stop_after_step=20000。
> Agent /root单执行者，沿用rg-v00-stage/rg-v00-stage-bag；GPU2:5583保留。无重复worker/网络源码变更/新Agent。

预览engineering_revision=false、discarded_unsaved_steps=0；resume事件11:15:56.992722，来源step014000完整checkpoint SHA b1a9a701fad67fa8f34af29e7e5a9febea012df9b76e62f2e43894ee4aa9974e。新worker命令带--resume-checkpoint该目录，CUDA_VISIBLE_DEVICES=3。stop API实际pause_requested20000，远端pause.request requested_at11:16:47.912956/stop_after_step20000。图谱revision59已保留原备注并添加“实际20k完整保存停止（原配方预算24k保留，v079）”。v078预算接口阻塞不再适用，本轮无需云端改预算接口；模型加载中不虚报已更新。

## v078 — 2026-12-04 10:40 真实执行回执

> 当前：008已安全暂停14000，20k预算缩减正式预览被拒；CPU/几何接口证据已保存交云端。未启动新训练/仿真。
> Agent：Codex /root唯一执行者；计划v078；主题rg-v00-stage / rg-v00-stage-bag；Git只读未提交，未改权限。

| 阶段 | 状态 | 真实证据 |
| --- | --- | --- |
| baseline-20k-interface | 受阻 | job b1k2026__v0__v00__train008 paused14000/24000，PID1813669退出，GPU3释放；完整14k SHA b1a9a701fad67fa8f34af29e7e5a9febea012df9b76e62f2e43894ee4aa9974e；Adam/scheduler/RNG/cursor存在并已发布hash，lr_used1e-5/Batch64。resume preview steps20000报strict resume retains the approved total step budget，无重试或重复worker。 |
| candidate-cpu | 已完成CPU范围 | a099679四文件精确同步；协议d93a52f生效20k。固定ace36d9上游pytest6passed2.71s含overlay；非真实模型验收。 |
| geometry-handoff | 只读证据完成 | 2026资产35joint/36link全字段r1pro-geometry-evidence-v078.json；61/25/23D、反归一化截断、相机/token缺口见cloud-handoff-v078.md；CAMERA_EXTRINSICS实为重复3×3K不能作外参。 |
| train-seen | 受阻未提交 | 宿主nvidia-smi exit0，双4090驱动580.196.07/49140MiB，used293/62MiB，与8765一致。8000采集preview报not a held-out validation episode，无放宽门禁、无sim/model job；短仿真预检待合法诊断入口。 |
| candidate-native-gate | 待云端 | 缺真实geometry/data hook、模型验收入口与合法版本注册，新20k未提交。GPU2:5583/PID206403保持ready。 |

剩余6000步按末50步均值3.34s约5.57h（另加加载保存），仅实际恢复后估算，暂停中无完成时间。详情[workflow/cloud-handoff-v078.md](workflow/cloud-handoff-v078.md)。

### 2026-12-04 09:50：用户授权一次4090维护重启

用户已取消六部件V0.1候选正式训练并暂停不必要真实模型测试。重启目标仅server-4090，非gpuserver；已知PID1493945是另一teleop任务，用户现已明确授权维护重启，但不单独kill。执行前A100 gpuserver的Train008 PID1813669/PPID1/Rsl、GPU3占36299MiB且72%利用率；5583 PID206403/Ssl、GPU2占6777MiB，原008快照与进程均未改动。此前测试已退出，无新增训练。

沙箱直接sudo被no-new-privileges拒绝，退出1，未触发重启。随后通过既有宿主用户systemd入口在确认hostname=server-4090后执行一次 `sudo -n systemctl reboot`，实际退出1、stderr为“sudo: 需要密码”，仍未触发重启；boot_id保持`e613bc72-abc7-428d-9b20-d378fe4fea2b`。未改密码/驱动/权限，未杀PID1493945。所需管理员操作：在server-4090维护窗口由具备sudo权限的管理员执行 `sudo systemctl reboot`；恢复后再核验新boot_id、两4090/580.196.07、8765与远端008。

### v076 2026-12-04 09:33：4090宿主故障已定位，等待管理员维护

工程 `rg-eng-eval` / `rg-eng-stage`，单Agent，只做必要运行验证，无网络/模型代码变更。真实宿主用户systemd环境 `nvidia-smi` 退出18，完整输出 `Failed to initialize NVML: Driver/library version mismatch` / `NVML library version: 580.196`，stderr为空；已加载模块580.178.04，磁盘modinfo/NVML为580.196.07。APT/DPKG证实今日06:28–06:31 unattended-upgrade升级驱动用户态包，系统自10月22日未重启。宿主设备节点/PCI都可见；沙箱无设备节点是另一限制，非宿主根因。8765 PATH正常、无相关环境覆盖，重载服务不能对齐内核模块。

未执行重启/卸载驱动/改权限/停止其他进程。宿主PID1493945为另一个teleop_vr_openflex任务且仍打开两卡，需管理员协调维护窗口；此刻不能宣称恢复或运行短仿真。内核日志无权限，明确不把No entries当无Xid。详细证据、管理员最短命令和云端最小状态修复交接见 [宿主诊断](workflow/4090-host-diagnosis-20261204.md)。本地未修改status代码或重载8765；Git仍只读未提交。

09:31远端008仍running/12945、GPU3/PID1813669；00812k推理A100 GPU2:5583/PID206403仍ready。train-seen/后续24k评估按v075保留，待宿主两卡nvidia-smi和8765真实显存恢复后再作已有入口短仿真，不占其他GPU，不重复评估。

### v075 continuation / 2026-12-04 08:50：自动流程实际状态核验

类别：科研（008同配方续训）+工程（阶段结果统计与资源核验）；主题/方案沿用 `rg-v00-stage` / `rg-v00-stage-bag` 与 `rg-eng-eval` / `rg-eng-stage`。未新增 Agent、训练号、调度器或仿真入口。

| 项目 | 事实 |
| --- | --- |
| 008续训 | 工作台 `b1k2026__v0__v00__train008`，PID `1813669`，A100 GPU3，远端 `nvidia-smi` 真实为 12244/24000（最近 metrics，08:50 前后），`lr_used=1e-5`、step_seconds 2.43–2.62、samples 783616；GPU3 36299MiB、利用率89%。原12k checkpoint/Adam/RNG/游标恢复证据沿用，18k/24k保存要求不变。未重启、未改配方、未迁移009。
| 008十态汇总 | 通过新 `WorkbenchClient` 读取六个原生批次：均 `complete`，共10 valid、1 success、0 invalid、9 `stage_timeout`；MCP缺失指标不再覆盖阶段证据。批次 `814293ae6092`、`9f72e33fe849`、`c739d2d9eec0`、`dc1ec465e57c`、`6c6ce242ee38`、`0b59d83ecee1` 保持原路径、job、视频和来源ID。无active评估。
| 统计修复验收 | `python3 -m pytest -q tests/test_workbench_stage_metrics.py`：4 passed。修复已在源码/新进程读取中生效；未重载长驻MCP/8765，因此不声称线上服务已部署，未重启工作台。
| train-seen候选 | CPU只读确认真实008 train split为 episode 8000/8001/8002，原始HDF5存在且registry含 `skill_3` 边界（1740–2146、2314–2613、1840–2130），原始SHA/episode路径可追溯。当前严格恢复/认证仍只接受validation入口；GPU3正在续训、4090 `nvidia-smi` 返回 exit18 且本会话无 `/dev/nvidia*`，未提交采集、认证或模型回合，不放宽门禁、不冒称train-seen结果。
| 资源与后续 | A100 GPU2 6777MiB/74376MiB free，现有008推理 `5583` PID `206403`；GPU3训练保留。4090 工作台 `local.ok=true` 但 `gpus=null`、`gpus_error=nvidia-smi exit18`，故不把它当空闲，不启动新仿真。24k十来源 roster 仍仅 workflow preregistration，现有单source worker不能自动调度成一批，未虚报排队。009 40k仍不自动评估。

train-seen 的只读候选清单及阻塞状态见 `workflow/train008-train-seen-v075.json`；候选仅登记原始路径、SHA和 `skill_3` 动作边界，没有写入 validation 注册表，也没有提交捕获/认证作业。首次定位后续若获得合法闭环资源，最小网络方向仅保留方案：在现有视觉特征与 61D proprio/state 编码进入 action head 的融合点增加零初始化残差支路（初始输出严格为零、基座与原 state_encoder/动作头冻结或按已批准配方训练），先以 train-seen/held-out 闭环证据判断是否需要；本轮未改架构、未开新网络训练。


### v074 2026-12-04 05:05：十个不同held-out抓袋起点已完成

类别：科研 `rg-v00-stage` / `rg-v00-stage-bag`；来源认证为工程 `rg-eng-eval` / `rg-eng-stage`。沿用v074已锁定计划，无新训练、无权重/语言/成功标准变更。

| 核验项 | 实际结果 |
| --- | --- |
| 评估完成量 | 008/step012000、checkpoint SHA `9ee7c3409820916d3594422fd1b97ab8fd3e3559e40c60bc1a5e8fdabf744e3c`，10个不同validation episode各1个有效阶段回合、1成功/9 stage_timeout、0无效。8180固定态重复不计入这10个。MCP `metrics=[]`，结论来自各评估原生 `stage_summary/stage_records`。 |
| 批次/GPU | eval003 `814293ae6092` GPU1；eval004 `9f72e33fe849` GPU1；eval005 `c739d2d9eec0` GPU0；eval006 `dc1ec465e57c` GPU1；eval007 `6c6ce242ee38` GPU0；eval008 `0b59d83ecee1` GPU0。两张4090均已实际承载来源认证/阶段评估；没有同状态换seed补数。 |
| 原动作正对照 | 10个source bundle均由来源专属官方原动作认证作业通过后绑定评估；每个bundle的认证job、回合来源、原生轨迹及可播放视频列于[逐回合报告](workflow/grasp-results-v071.md)。8190/8187都在eval006完成；8183在eval005完成，均未重跑。 |
| 末端测量 | 现成CPU统计规则下，仅8187出现显著实测闭爪：首次阈值tick178；闭合端点tick183，right_eef_link原点相对袋对象原点base坐标(+1.9,-11.8,-3.8)cm，距离12.5cm。另9回合未达到显著实测闭爪阈值，实际落爪位置记不适用；最近点另列，绝不当落爪。定义+x前、+y左、+z上；不是袋表面或夹指接触距离。 |
| 录像 | 10段视频均存在；本轮对工作台 artifact API 做了单字节HTTP Range核验，全部返回206。工作台入口和逐段视频链接在报告中，状态为待用户人工视频核查，不先作行为归因。 |
| 当前资源 | 05:03工作台：4090 GPU0 1263/49140MiB、GPU1 6188/49140MiB且利用率35%（有未归属占用，不再叠加）；A100 GPU2 6777/81920MiB，原008推理5583/PID206403仍ready；GPU3 36MiB。无活动B1K评估。A100 GPU0/1满载且未触碰；009仍按既有complete/40000状态保留。 |

10态中9个阶段超时、仅8187成功，说明该checkpoint在这些held-out状态上表现偏低，但不足以归因“训练步数不够”或判定训练态也未学会。按v074条件检查，现有train-seen快照/认证入口仍被限制为validation split，没有可直接合法使用的008训练split bundle；故没有提交train-seen评估，也未放宽门禁或扩建恢复能力。 |

### v074 2026-12-04 04:51：新认证双起点模型评估运行中

类别：科研，沿用`rg-v00-stage` / `rg-v00-stage-bag`；工程恢复/认证沿用`rg-eng-eval` / `rg-eng-stage`。接续计划[v074](workflow/plan-v074.json)，单执行者；未增加训练或改变权重/成功标准。

| 节点 | 实际回执 |
| --- | --- |
| 既有来源去重 | 8187 capture `20261204-022116-16667aad` 与 cert `20261204-023859-73068e34` 均complete/passed；8190 capture `20261204-021058-8b13ee06` 与 cert `20261204-023326-1f6f3dc2` 均complete/passed。两者已经在eval006评过（8187成功、8190有效失败），8183已有eval005；均不重跑。8189认证`20261204-030811-1e7e3203`失败，未作评估起点。 |
| 新来源认证 | 8191采集`20261204-033726-724a51e1`/PID688666与8192采集`20261204-034625-055d0358`/PID693392均complete；短认证`20261204-041205-0ce212ff`/PID705450与`20261204-041206-3740305e`/PID705463均complete、passed。bundle SHA分别`b692b97a…ab8bd50`、`0f2ea879…12ee82`。两者为本地审计validation，不声称远端官方同字节身份。 |
| 正式评估 | 工作台preview/start后真实job **`0b59d83ecee1` / eval008**，状态running，父PID719798，4090 GPU0双环境：8191/instance11/seed42和8192/instance12/seed43，各1个不同物理起点；同checkpoint SHA`9ee7c340…f744e3c`、原语言、TE on/RTC off，A100 GPU2 `172.28.62.17:5583`/PID206403，health HTTP200。 |
| 实跑进度 | 04:51两环境均已启动OmniGibson、连上5583，逐步轨迹正在写入：env01约422/858控制tick、env02约404/616；GPU进程表对应PID719813/719807。`evaluation.json`仍running且metrics=null，不能记有效/成功或失败。两MP4已创建但仍为增长中的文件：`env01/videos/env01-ep8191-f1332-f1761-r001-a01.mp4`、`env02/videos/env02-ep8192-f1207-f1515-r001-a01.mp4`；结果待终态后核验闭爪/最近EEF距离与来源位姿。 |
| 调度约束 | 4090 GPU0实占约29228/49140MiB，当前双环境运行正常。GPU1有未归属进程PID1493945、占6188MiB且约46%利用率；未触碰或叠加仿真，以免影响其他作业。目标此前已有9个不同held-out起点结果；本批至少1条有效即可达10，若一条无效不结束另一条，若两条均无效再用新的不同来源补位，不重跑8183/8187/8190。 |
| 训练保护 | 工作台实读Train009 correction001为complete/40000、worker_alive=false；不重启/续训。未触碰A100 GPU0/1、Ada或其他任务。 |

### v073 2026-12-04 03:46：双4090并行补充两个不同held-out来源

沿用Train008/step012000，科研归属rg-v00-stage/rg-v00-stage-bag；工程来源认证沿用rg-eng-eval/rg-eng-stage；本轮计划[plan-v073](workflow/plan-v073.json)，没有新训练、模型设置或Agent。

核对前批真实终态：8185评估 **6c6ce242ee38 / eval007** 已complete、returncode 0，原生产物 `train008/step012000/eval/task040/eval007/evaluation.json` 记1 valid、0 success、0 invalid、1102步、stage_timeout；视频 `videos/ep8185-f1622-f2173-r001-a01.mp4`。结合此前各批，目前已评估9个不同held-out物理起点（8180、8181、8182、8183、8185、8186、8187、8188、8190）；当前已知成功1个、失败8个，8180重复固定态仍只计一个来源。

**8191** 精确边界采集job `20261204-033726-724a51e1`，GPU1，WorkBench PID 688666/start 367499450，episode 8191 / instance 292，HDF SHA `3b2971d61bcc20a4c4bd67c178dd344ec1d86cd1bc2cc331927a919c77889a18`，动作边界1332–1761，状态running。当前restore报告仍为初始化状态（attempts为空），没有认证结论，不能记为模型回合。

**8192** 工作台preview HTTP200，GPU0空余47204MiB（预览门槛16000MiB），确认本地审计validation HDF SHA `ca14c426311a4b9e901756607ab992976869c05d32f3bd0b6e2361701e8db8f6`、episode8192 / instance293、原动作边界1207–1515；正式start HTTP202，job `20261204-034625-055d0358`，GPU0，WorkBench PID 693392/start 367553307，当前running。8191与8192皆未确认远端官方同字节身份；来源按本地审计validation表述。

原来源复核：8190采集`20261204-021058-8b13ee06`与短认证`20261204-023326-1f6f3dc2`均complete；8187采集`20261204-022116-16667aad`与短认证`20261204-023859-73068e34`均complete；其模型结果在eval006为2有效/1成功（8190 750步失败，8187 207步成功）。已认证8183也已有科研评估 **c739d2d9eec0 / eval005**，1有效/0成功/0无效、602步；不重跑8183填充双环境或冒充新增状态。下批目标使用两个未评的新来源8191/8192各一次；请求草稿[train008-source8191-8192-eval-v073.json](workflow/train008-source8191-8192-eval-v073.json)已保存但尚未preview/start，必须待各自认证bundle发布后再提交。

资源核对：8765服务监控显示GPU0在8192启动前已用1283/49140MiB，GPU1因8191作业用14436/49140MiB；未启动4090推理。A100 GPU2:5583健康检查HTTP200，既有00812k策略；009 correction001由正式训练API回读running，PID3909103、39420/40000、GPU3、`worker_alive=true`。本轮未停止/改变009，也未触碰A100 GPU0/1、Ada或其他作业。宿主`ps`在当前执行沙箱不可见，因此PID以工作台持久`process.json`/训练记录为据，不额外声称仿真子worker PID。

后续：两份采集分别完成后各按现有official_stage_certification入口及原成功阈值认证；认证通过后在4090单卡双环境评估两个新状态（各1有效单元），维持12k SHA `9ee7c3409820916d3594422fd1b97ab8fd3e3559e40c60bc1a5e8fdabf744e3c`、task_description、TE on/RTC off和5583。认证失败时保留证据并用下一个不同validation来源补位；不重复8185等已评来源，不把采集计作10态之一。落爪距离、最近点、终止点及视频按实际原生轨迹另列，未闭爪不报告落爪距离；结果等待用户人工视频核查。

### v072 2026-12-04 03:10：第八态原生成功，继续末两态认证

03:18：已认证source8185不等候8189，正式单环境评估启动 **6c6ce242ee38 / eval007 / 4090GPU0 / wrapper PID677814**；同00812k SHA9ee7c340...、原语言/TE on RTC off/A100GPU2:5583/PID206403、source8185/seed42/1回合，输出train008/step012000/eval/task040/eval007。preview确认实例映射GPU0:[5]、无新推理服务、checkpoint及identity正确。当前8个不同状态已有完成成绩，8185运行中、第九候选8189认证中；评估结果尚待原生stage diagnostics。

03:12补充：8185认证20261204-030124-8111b6f9已complete/606.24秒，roundtrip/stability/precondition/initial-goal-false及原动作510步成功；bundle SHA88df5f322d1f8cd2b5a1a6156149ca7df4e6843646737accaaf8031d2f32a004已正式stage_bundle preview/write发布，现共9个合格来源。8189认证仍运行，最终双环境请求train008-finalstates-eval-v072.json已保存但未提交，不能称排队/运行。GPU0等待第十来源认证配对，不重复旧态凑数。

eval006/job **dc1ec465e57c** 已complete/exit0，两环境2有效、1成功、0无效。source8187/seed43原生阶段success、207步；source8190/seed42有效失败750步/stage_timeout。累计8个不同held-out物理起点已模型评估，1成功7失败；8180旧重复14回合仍只计1态。保持同00812k SHA/语言/TE on RTC off/A100GPU2:5583，结果待用户人工视频核查，未自行判定行为原因。

8187首次命令尝试tick172；首次显著实测闭爪tick178，EEF−袋原点base xyz=(-0.17110,-12.18338,-3.09416)cm、距离12.57131cm；末次显著闭爪tick188、距离12.38415cm，末次命令段闭合端点tick203、xyz=(+4.97858,-12.38550,-2.96858)cm、距离13.67476cm。最近tick166/11.62390cm，不以最近点代替落爪；EEF link原点尚非已核实指间接触中心。8190全程command+1、无显著闭爪，最近tick1/100.19615cm、终止120.41994cm，无落爪距离。两视频HTTP206且完整207/750帧，入口见持续结果报告。

8189采集 **20261204-025011-10f4d667** complete/926.81秒、精确990/1616边界齐全；通过正式preview（GPU1空余42321MiB）/start实际启动其短认证 **20261204-030811-1e7e3203 / PID672664 / start367323876 / GPU1**。GPU0继续8185短认证 **20261204-030124-8111b6f9 / PID668902**；两者仍非模型成绩，成功认证前不计第九/十态。下一模型批次待两者通过后同卡双环境各1回合，未称已排队。未修改执行代码/认证阈值或任何现有作业。

009原GPU3/PID3909103仍running、38644/40000、lr_used1e-5、worker_alive=true；GPU2:5583原推理保留。当前执行沙箱看不到宿主GPU驱动/PID，nvidia-smi与ps不可作为宿主无作业证据；资源与PID以8765实时服务监控和原生持久作业身份交叉核验，不改权限/网络。.git只读，未提交/推送。

### v072 2026-12-04 02:33：继续十个真实起点，核查训练态对照入口

单一Codex /root；科研rg-v00-stage/rg-v00-stage-bag、工程rg-eng-eval/rg-eng-stage；[计划v072](workflow/plan-v072.json)继承v071同权重/协议/资源约束，不新训练或改变方法。已评5态不重复；8183合格待评。8190采集20261204-021058-8b13ee06已complete，1267/1642精确边界完整、passed=true；现有正式preview/start启动其短原动作认证 **20261204-023326-1f6f3dc2 / GPU0 / PID650415 / start367115430**，启动前空余47208MiB。8187采集20261204-022116-16667aad / GPU1 / PID644078继续，起点1808已捕获，尚需完整采集和新鲜短认证；不能计模型回合。

采集读回（不是模型恢复实测）袋base xyz/cm：8183=(117.732,-17.352,97.207)，8187=(105.801,-10.964,97.207)，8190=(102.470,-1.417,97.217)。比原8180/8182/8188横向9–12cm有更大跨度，但机器人姿态、相机/关节、袋pose也随示教变化，不能冒称单变量受控横移或先作因果判断。准备8183/8190双环境请求train008-newstates-eval-v072.json，**尚未提交模型评估**，必须等8190原动作成功认证并正式发布。另一张卡继续不同来源恢复；8185/8189未提交、未声称排队。

训练态可学性入口只读核查已完成：snapshot_requests.py:requests严格要求ep.split=validation，stage_bundle.py还核验spec.requests.split=validation；heldout_exact.local_source复用同一门禁，现有六份native bundle均为validation。没有可直接使用的2–3个008训练态认证快照/独立正式入口。按用户要求停在建议，不私放门禁、不改框架或大规模离线诊断；目前不能以未见态失败区分训练态未学会/泛化失败，更不能据此认定单纯步数不足。009原GPU3/PID3909103仍running37842/40000、worker_alive=true；A100GPU2原5583推理保留。`.git`只读未提交/推送。

02:37：按“已认证先跑”，正式标准单环境preview/start已提交 **c739d2d9eec0 / eval005 / wrapper652683 / 4090GPU0 / source8183 / seed42 / 602步预算**，同00812k SHA9ee7c340...、TE on RTC off、原语言、A100GPU2:5583、科研分母eligible=true/engineering_smoke=false。GPU0另有8190认证，相互独立，单模型环境+单认证环境合计2个sim；single preview空余44906MiB，原单环境门槛10240MiB通过，未绕门禁。目标余5态为奇数，此批1态，后续8190/8187和8185/8189各按双环境配对，不重复固定态；配置train008-source8183-eval-v072.json。初次把长度1列表传多环境入口被400拒绝，未启动；随后使用正式单环境参数预览通过再提交，没有改后端或安全门禁。后续pair请求train008-newstates-eval-v072.json已改为8190/8187，仍未提交，旧8183/8190草稿没有启动。

02:45：8187完整采集通过966.63秒；短认证start响应超时后对账得到真实 **20261204-023859-73068e34 / GPU1 / PID654555 / start367148703** running，没有重发。8190短认证20261204-023326-1f6f3dc2已complete598.40秒，roundtrip/stability/前置条件及原动作331步成功，bundle SHA6f562d6d3a8f7c0c4c9aac39c114c9e7f908da79f667142a3f659c0b45484495经正式stage_bundle preview/write发布；合格不同来源现在7个。GPU0已接续8185精确采集 **20261204-024435-80ccd3e8**，preview实际空余38090MiB，与8183模型单环境共卡，不新增推理。8183原生日志已unit_start、仍在恢复，没有将其计完成回合；8189尚未提交。



### v071 2026-12-04：008多真实起点实际评估，闭爪与最近点分开计量
03:02（v072接续）：8185采集20261204-024435-80ccd3e8 complete/1622、2173两边界齐全，正式preview free47176MiB/start后对账得到短认证 **20261204-030124-8111b6f9 / GPU0 / PID668902 / start367283227** running；start响应超时但真实job已存在，没有重发。8189采集20261204-025011-10f4d667仍运行，尚未称认证或模型成绩。eval006两个环境均已真实连接5583并执行model_action：03:02 env01/8190 tick362、env02/8187 tick207，端到端各3.702/3.718控制步/秒；不是纯模型延迟。原生model_action未单列RPC耗时，不伪报纯推理P95。模型恢复实测袋base xyz/cm为8190=(102.572,-1.243,97.077)，8187=(105.905,-10.790,97.079)。

资源/训练：GPU1三sim时实测30813MiB/49140MiB，留约18GiB，不见OOM；无4090模型推理。009仍原3909103/GPU3，最近38334–38383共50步mean2.646673秒，对比批前37009–37058 mean2.794033秒未见下降，lr_used1e-5、cuda_peak_bytes36921530368，数据游标随训练继续；未暂停/重启/改参/迁移。备用来源8191/8192/8193/8195/8196/8197/8198/8199只读元数据核对可走现有精确边界路径，若当前认证失败才替补，未启动备用仿真或额外模型回合。

02:52（v072实际状态）：8183模型c739d2d9eec0/eval005已complete，1有效0成功0无效、602步stage_timeout。全程右gripper command+1，无显著闭爪；最近tick158/29.03638cm、base xyz=(-10.74099,-24.66687,+10.92192)cm，终止69.67431cm/(-37.73801,-50.28511,+30.02932)cm；无落爪距离，不用最近点替代。视频602帧/30fps/20.07秒、HTTP206通过，准确入口及初始/事件袋pose已补结果MD/统计JSON，待用户视频核查。现累计6个不同状态已模型评估。

8187认证20261204-023859-73068e34 complete610.61秒、恢复往返/稳定/前置条件合格、原动作357步成功，bundle9f164acd...已preview/write发布；合格来源共8个。正式preview/start已提交 **dc1ec465e57c / eval006 / 4090GPU1双模型环境 / wrapper662307 / worker662309、662310**，env01 source8190/seed42/预算750，env02 source8187/seed43/842，每态1回合，同00812k SHA/原语言/TE on RTC off/A100GPU2:5583/206403，research_denominator_eligible=true、engineering_smoke=false，尚在加载。原生spec明确snapshot910d9a79.../167b0fdc...与各自成功认证绑定，未重复8183。

资源排布：跨卡双模型preview被现有“stage diagnostics require two environments on one GPU and a shared model service”门禁400拒绝，未绕开或修门禁。恢复标准GPU1同卡双模型，preview实际free40097MiB>=用户32GiB阈值；GPU1同时有独立8189采集 **20261204-025011-10f4d667/PID661118/start367215924**，GPU0为8185采集 **20261204-024435-80ccd3e8/PID657935/start367182277**。当前总四个sim，为GPU0采集1/GPU1采集1+模型2，不冒称每卡两个模型环境；两采集均仍需新鲜原动作认证，未计10态完成。没有新增推理/训练、网络修改或Agent，未碰009原进程和其他GPU。


单一Codex /root；科研rg-v00-stage/rg-v00-stage-bag，工程rg-eng-eval/rg-eng-stage。[计划v071](workflow/plan-v071.json)、[持续结果/视频清单](workflow/grasp-results-v071.md)、[逐回合CPU统计](workflow/grasp-statistics-v071.json)。用户本轮授权两4090仅仿真、每卡模型双环境，现成A100GPU2:5583，同00812k SHA9ee7c340...，009 GPU3原训练保留；不触碰其他GPU/作业。

| 计划阶段 | 实际事实 |
| --- | --- |
| certify-new | 复用修正后的8186精确采集20261203-230934-76eb3bc0，正式preview/start后运行原动作短认证 **20261204-013150-f4ac4895 / GPU0 / PID615430 / start366745864**，1608:2093余段，原阈值与成功谓词不变。新增8181本地validation精确采集 **20261204-013412-06270d63 / GPU1 / PID617303 / start366760021**，1506:1849。提交超时已核对jobs与process，无重复提交。两项尚未完成，未计模型分母 |
| minimal-restore | 现有heldout_exact/restore_workbench仅移除8182/8186/8188来源白名单，改为核验既有审计validation且单skill_3；原HDF SHA、边界预算、无拓扑变化、物理认证门禁不变。8181/8183/8185/8187/8189/8190本地源哈希/边界已CPU核对，尚未宣称认证通过。HTTP服务此前按KillMode=process正常局部重载一次，8186worker保留。未新建平台/调度器/Agent |
| grasp-report | 新增CPU统计grasp_statistics.py，不改变在线执行源码/成功标准。显著闭爪须smooth命令至少5mm inward及实测平均指q下降5mm持续3tick；分首/末闭爪、最近点、终止点。8182/8188 command全程+1、q约0.05m，**无实际闭爪，落爪距离不适用**；最近距离16.55/16.82cm只是最近点，base signed xyz分别(-10.01,-10.76,+7.62)/(-1.70,-15.48,+6.34)cm。参照right_eef_link到袋原点，非已确认接触中心。旧q微降0.1mm事件不当抓取。完整视频待用户复核 |
| evaluate-new | 8180/8182/8188累计3个已评不同状态，原重复8180不计泛化。当前两卡采集/认证各单环境，尚无本轮新增模型eval job；合格新来源成对后按正式接口双环境提交。不重复旧态凑数 |
| lateral-control | B组尚无安全支持的横移入口；请求字段无物体pose、快照hash不可改；未为0/±5/±10cm干预私改快照或扩建框架。缺合法干预、支撑/无穿模/稳定/可达正对照。A组继续不受此局部缺口影响 |
| validation | 本轮定向CPU测试11 passed、6 subtests passed。代码/计划/记录本地保存，.git只读未commit/push；未改权限/训练配方/009原进程 |

01:48更新：8186认证已complete626.78秒，roundtrip/stability/前置条件与原动作435步成功，bundle7fb313ba...已由现有stage_bundle preview/write发布。GPU0接续8183精确采集20261204-014307-27174bf8/PID622404/start366813507，preview空余47208MiB。8181精确采集已得到起点帧1506（袋base-y约5.28cm，capture读回值，非模型事件），尚需完整采集终态及短认证。009 GPU3原PID3909103继续36718/40000，A100GPU2原推理PID206403/5583不变；两段已有视频Range读取206。暂未声称本轮模型双环境已启动。

02:04实际提交：8181精确采集complete943.84秒，短认证20261204-015053-be4f1208/PID626617已通过恢复/稳定性/前置条件及原动作289步成功，bundle29bb6b1e...已正式登记。8183采集20261204-014307-27174bf8 complete967.05秒，GPU0短认证 **20261204-015959-4c650dd5/PID631277/start366914720** 正在运行，未计模型回合。正式launch preview200/start202后新增科研模型评估 **9f72e33fe849 / Train00812k/eval/task040/eval004**，wrapper **634007**，GPU1双环境 **634009/634010**；env01 source8181/seed42/686步预算，env02 source8186/seed43/970步预算，各1回合。两份原生spec逐来源snapshot SHA fda58e9f.../9d3eacc0...，同权重SHA9ee7c340...、原语言、TE on RTC off、A100GPU2:5583/PID206403/connection-v1；research_denominator_eligible=true、engineering_smoke=false。真实启动前空余42321MiB>=32GiB。当前仿真加载，暂无完成有效回合；不能将running当已完成。

资源/后续：009原PID3909103/GPU3保持，新模型评估前37009–37058共50步均2.794033秒/步，LR1e-5，峰值36921530368字节。5583正式healthz HTTP200；误用/health的一次只读请求产生WebSocket握手日志，已纠正，不当策略推理失败。4090旧5581两项服务记录均stopped，未另启本地推理。A组原3态已评+本轮2态运行+8183认证+8185/8187/8189/8190待采集/认证，累计10态尚未达成；后四来源未排队，不声称自动触发。B组仍缺安全干预入口，未启动。视频均待用户复核，不先作行为归因。

02:15实跑核验：eval004两个真实环境已连续写入331/332控制步及模型动作，各约3.7端到端控制步/秒（不是纯推理耗时）；首个真实请求已覆盖远端5583共享服务，原生逐步物理/动作/右EEF/手指q数据齐全。009仍原PID3909103，37395–37444共50步均2.760168秒/步，LR1e-5、峰值36921530368字节；相对启动前未见持续吞吐下降。8183认证20261204-015959-4c650dd5已通过，原动作269步成功并发布，现在共有6个认证来源。GPU0已继续8190精确采集 **20261204-021058-8b13ee06 / PID638820 / start366980638**，preview空余47192MiB，start202并核对running。8183模型回合尚未提交；仍待不同新认证来源配对。没有新增4090推理或改009训练。

02:24续接核验：eval004 **9f72e33fe849** 已complete/returncode0，两个环境各exit0；8181/8186分别686/970步stage_timeout，合计2有效、0成功、0无效。逐步CPU统计已补入grasp-statistics-v071.json：8181命令全程+1，8186最低0.99609375、指q最大内收约0.0934mm；均无显著闭爪，首次/最后落爪距离不适用。最近距离15.53887/20.18354cm、base signed xyz=(+0.58870,-12.84166,+8.72936)/(-3.52959,-19.78160,+1.89881)cm，终止距离36.44387/91.89220cm；最近点不冒充落爪。两完整视频HTTP206/ffprobe通过，686/970帧、30fps，入口在grasp-results-v071.md，均待人工视频核查。累计5个不同状态已模型评估，6个已认证；目标10态仍未完成。

GPU1在eval004终态后正式preview/start **8187采集20261204-022116-16667aad / PID644078 / start367042439**，preview实际空余42321MiB；API回读running、OmniGibson已启动，非模型成绩。GPU0继续8190采集20261204-021058-8b13ee06，已捕获起点1267但尚未采集终态，未冒称认证通过。当前两卡各一个必要工程恢复环境，尚非四个模型环境；8183已认证待不同新来源成对提交，8185/8189尚未提交，无现成cert→eval依赖，未声称自动排队。A100GPU2:5583/PID206403服务保留供后续模型回合，009 GPU3原PID3909103/worker_alive=true继续37638/40000；未改变任何原训练/推理配置。现有定向CPU测试11 passed、6 subtests passed。

### v068 2026-12-03 17:21：00812k固定未见抓袋小批已正式启动

类别科研；主题/方案rg-v00-stage/rg-v00-stage-bag，工程测量沿用rg-eng-eval/rg-eng-stage。单一Codex /root。[计划v068](workflow/plan-v068.json)、[真实来源清单](workflow/train008-fixed-provenance-v068.json)、[推理请求](workflow/train008-fixed-inference-v068.json)、[评估请求](workflow/train008-fixed-eval-v068.json)。科研身份V0.0 / b1k2026__v0__v00__train008 / step012000，同SHA9ee7c3409820916d3594422fd1b97ab8fd3e3559e40c60bc1a5e8fdabf744e3c。未新建训练/Agent/调度器。

| 计划阶段 | 实际事实 |
| --- | --- |
| provenance | 抓袋为task040_1967bff4ce71（pick up from台面），非task040_188a33b94c78（place in炉内）。真实训练split180、validation20；训练候选8000–8004有原始HDF5映射和阶段索引，但没有已认证物理起点。扫描全部现有stage_bundle只有8180。snapshot_requests明确只收validation，restore_workbench/official_raw明确固定8180/raw402800，load_bundle强验validation；不绕过这些门禁，不把相同seed/instance叫训练集 |
| prepare | 采用用户已批准的后备方案：固定未见8180/raw402800/demo_0/action1377，snapshot52e021b77760486d95256c224021a0cda212a8d57b8ca9a9a3aacb6bac54c822。原认证20261201-020825-0ea0060c含roundtrip/stability通过、原始动作446步成功、hold3，复用这项物理证据，不计模型分母。原00812k的8aded4481097本来也从同固定快照恢复10次、seed42–51，不能说是10个随机物理初态；新批明确小重复+3D度量，非新的训练集证据 |
| measurement | 仅改stage_native.py：抓袋执行记录中增加两臂eef减袋原点3D（世界/机器人base坐标，+x前/+y左/+z上）、实际手指q、首次距袋原点<=10cm与首次均指q减少>=0.0001的闭合事件；原model_action、每步物体pose/q/视频保留。事件缺失不填0；袋原点距离不是已认证接触目标误差，闭合运动不是意图判断。只读测量，不输入策略，不改物理快照/任务/控制/成功判据。示教同事件位置尚无现成对照，未冒称已有。45项定向CPU测试通过5.77s，diff检查通过 |
| evaluate | A100正式inference preview200/start202，GPU2独立5583/PID206403/start1462894770，ready、远端healthHTTP200，与0095582/PID157843共存。两模型GPU2实测13295/81920MiB，余68625MiB。源码仅通过原sync once/if_changed，digest3c9560a2f5062e6b169abbffeb6d8809f923fda208c5b96573163ee642eb08d4；没有重启HTTP或任何旧worker/冻结训练。正式eval preview200核对同SHA/8180/同state_ref，两env各2，再start202：**64e940f381e3**，wrapper299563、双worker299584/299585，4090GPU1；输出train008/step012000/eval/task040/eval002。启动前GPU1余42952MiB>=32GiB；无4090推理 |
| receipt | env01 seed142/144、env02 seed143/145，固定同快照、原任务语言、TE on RTC off。两env日志及runner均已生成，当前启动/加载OmniGibson，0完成有效，尚未核验首条model_action/3D写入及本批请求延迟，不能报回合已完成。远端模型不支持按回合reset seed，142–145仅评估侧随机seed，非严格独立策略seed。009原9fa746a2d250/GPU0/wrapper279653仍running；训练原3909103/GPU3到25903，未中断/迁移/改参。A100GPU0/1、Ada和其他用户进程未触碰 |
| training-advice | 00812k已完成、Batch1×8×8=64；180训练episode、原帧583195、抓袋有效anchor68665（验证19/20有抓袋）；消费768000样本，约11.1847样本量覆盖，真实完整分片epoch11轮。epoch6/11训练loss0.01654/0.01266，第12未完轮0.01289，最终日志loss0.0137；现有完整保存4k/6k/9k/12k。现有loss仍下降但不能证明步数不足。先读固定对照/真实训练态表现；若后续支持欠拟合，再建议同配方低LR追加至24k、完整保存18k/24k（约22.37覆盖），必须看当时空闲GPU和当前009需求决定，本轮未启动续训 |
| offset | 现有正式请求无物体pose干预字段、无固定训练认证快照，不私改snapshot/任务实现±2cm，独立诊断待办。5训练态×2的10回合主目标尚未实现；缺口为训练split精确恢复/认证入口及策略回合seed传递，不假称本批4未见态替代完成 |

main其他修改保留，.git只读，本轮代码/计划/记录已本地保存，未提交/推送。

### v067 2026-12-03 17:00：原生逐批结果、空卡优先及25k安全续跑

单一Codex /root；科研沿用rg-v00-stage及rg-v00-lr/rg-v00-lr-009-low，工程沿用rg-eng-eval/rg-eng-lifecycle。[计划v067](workflow/plan-v067.json)接续v066；[逐批原生结果报告](workflow/evaluation-results-20261203-v067.md)保存时间、SHA、产物、行为和录像索引。

| 计划阶段 | 实际事实 |
| --- | --- |
| results | 今天启动并完成8批：60有效阶段单元+3完整任务回合，共63、3成功均009原20k关门；另1批25k运行。前日跨夜完成错误LR30k另计10回合，按完成日期为9批73有效3成功。00612k开门0/10，00812k抓袋0/10，009原20k抓/开/关/开机分别0/10、0/10、3/10、0/10，Radio两种语言均超时。阶段null不当0；Radio无效字段未单列，不伪填0。已读原生evaluation/stage_records及代表seed42已有progress，不做新诊断 |
| running25k | 原两个sim确已连接GPU3:5580后，25150–25199均3.82673秒/步，相对25100–25149均2.72148秒，吞吐下降约29%超15%。正式pause原9fa746a2d250（0已完成有效）并保留中断证据；停止无依赖Radio82063/5582及原25k推理133395/5580。未停止、重启或改参训练3909103 |
| allocation | GPU2新25k推理157843/start1462733209、172.28.62.17:5582 ready，同SHA d9e346a0ee5b7acad9eb75be4b1d717adf57a15d511bac963bb53431ad4816ad。原选GPU3原因是GPU2驻留Radio被旧逻辑整卡排除，并非显存不足。最小修正：精确匹配ready服务优先；授权[2,3]池无训练卡优先，其次本训练共卡；允许足够显存的同卡独立服务，新模型门槛10GiB（8GiB+2GiB余量）；4090只仿真，双环境>=32GiB。30k继承 |
| recovery-fixes | 首次中断0有效时预览错误推进至seed52/53，未提交错误配置；CPU失败复现后修正补原预算保持42/43，显式追加行为不变。自动依赖可回挂人工续跑的同job，不重复派发，保留pause/review/resume历史。未直接编辑持久状态文件 |
| CPU/deploy | 6个定向测试文件61 passed in5.90s，diff检查通过。确认无active提交pipeline，仅SIGINT HTTP主进程、正常success/inactive后start原unit（KillMode=process），新主PID278899；训练3909103及推理157843未变，不重启GPU作业栈。代码改动仅现有auto_evaluation适配/管理、原生resume及对应CPU测试 |
| resumed receipt | 正式preview200核对V0.0/同25kSHA/实例0,1/seed42,43/5+5，再start202。同job9fa746a2d250、同eval001输出，wrapper279653、sim279654/279655、4090GPU0，env06/env07日志已记录seed42/43、公共实例301/302及OmniGibson初始化。启动前工作台GPU0余47912MiB、GPU1余42952MiB，均>=32GiB。目前加载场景、暂无完成有效回合，未冒称连接完成 |
| handoff | 原计划b12f4dfc81796727de622570已25k evaluating/回挂9fa746a2d250，30k waiting_checkpoint，40k review/manual_gate，last_error=null。009原PID3909103仍running，25420/40000、lr_used1e-5，25340–25420共81步均2.74525秒、显存峰值36921530368字节，采样游标推进，速度恢复。不重复Radio；6k/12k开门都0/10且暂无趋势价值，本次不补9k，不为占卡新增实验。40k/是否停止续训须看25/30k结果 |

main及其他会话改动保留。.git当前只读，本轮代码/计划/记录已本地保存，未commit/push，不再次排查权限。

### v066 2026-12-03 16:28：旧009 review已正式恢复，25k/30k依赖已生效

类别工程，主题/方案rg-eng-eval/rg-eng-lifecycle；服务的科研评估仍为rg-v00-lr/rg-v00-lr-009-low。单一Codex /root执行，[plan-v066.json](workflow/plan-v066.json)接续v065，用户明确批准最小后端修复、必要时经验证安全局部重载。research-graph revision58归属已核对，未伪造新科研训练、GPU工程作业或评估ID。

| 计划阶段 | 实际事实与证据 |
| --- | --- |
| inspect | 旧计划b12f4dfc81796727de622570仅25k review、无pipeline/evaluation ID；原创建API禁止静默覆盖，只有register/cancel。review终态不会因训练后来恢复自动重新派发，这是本次根因。009仍为同一correction001/PID3909103，从原00920k继续，不使用append001 |
| repair | 仅修改workbench/jobs/auto_evaluation.py、benchmarks/b1k2026/evaluation/auto_evaluation.py、workbench/api/server.py，新增tests/test_auto_evaluation_recovery.py。新增正式recover API的preview/confirm、计划版本摘要校验、唯一请求id/内容摘要、审核原因及原配置/item历史；同一资源锁串行tick与恢复，未知pipeline/已有active或complete拒绝重发或回挂完成结果；核对运行训练身份、预算/保存点，派发前再次核验SHA身份。新增显式推理优先卡列表与强制双环境配置，空余>=32GiB才双环境，不足进入原有waiting_resources，不改变其他计划默认排布，不新增调度器或UI |
| CPU验收 | 先运行新测试复现缺失recover方法，再实现。最终命令`python3 -m pytest -q tests/test_auto_evaluation_plan.py tests/test_auto_evaluation_matching.py tests/test_auto_evaluation_recovery.py tests/test_evaluation_pipeline.py tests/test_b1k2026_evaluation_controls.py tests/test_v12_workbench_route.py`：**58 passed in 5.66s**。覆盖review恢复、未完整发布不启动、资源繁忙排队、并发恢复/并发tick仅提交一次、幂等请求不改历史、内容冲突/过期版本/错误SHA/死worker拒绝、active/complete/未知收据防重、其他依赖不变、持久重载、HTTP路由、双环境预算及GPU2→3优先。git diff --check通过 |
| deploy | 已核实8765 systemd单元KillMode=process，wrapper以start_new_session独立启动；无queued/starting/loading/initializing流水线。已有DetachedEvaluation/恢复测试通过。仅对HTTP主进程发送SIGINT，finally实际保存含两项当前评估PID/start token的持久记录，unit正常success/inactive；随后通过原systemd单元start，新HTTP PID253507。未修改unit、重启机器/训练/仿真或停止推理；本次局部重载后原GPU worker继续运行 |
| recover | 正式POST /api/training/auto-evaluation/recover的preview及confirm均HTTP202。request_id=`train009-reviewed-recovery-20261203-v066`；预览revision=`c56aa25bfd152bacf0e6c5caa5b5030364a4a6a7bd46a1b60764fb42e00e2ca6`；请求内容SHA=`960050a3517b4e5e21a90a6ff9b0d6308c515967de8144959991b17acf1638b3`。同一计划**b12f4dfc81796727de622570**，依赖step25000原item **waiting_checkpoint**，step30000新增 **waiting_checkpoint**，step40000 **review/manual_gate=true**。同一run、episodes10/full/seed42、inference_gpus[2,3]、require_dual_environment=true。原review错误及updated_at1796272624.1368124保存在recovery_history.previous_items，恢复历史1条。没有手工编辑状态存储，没有新建重复实验。实际配置见[恢复请求](workflow/auto009-recovery-20261203-v066.json) |
| receipt | GET auto-evaluation HTTP200、last_error=null；其他009原训练/007计划item及006当前依赖未被本恢复改写。009仍running、PID3909103、**24813/40000**、worker_alive=true、lr_used1e-5；最近50步24764–24813 mean2.77249秒、峰值36921530368字节，训练未重启/改参。**25k尚无完整发布checkpoint，因此暂无25k pipeline/eval job ID**；权重完整后由既有15秒依赖循环检查资源，繁忙正常排队。资源排队/去重的故障条件本轮为CPU模拟验收，未冒称真实25k已派发。30k同计划后续依赖，40k必须人工结合25/30k结果决定 |

已核对原始来源：parent `/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint`，parent SHA **2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8**，parent_step20000；manifest SHA **2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786**；当前recipe SHA **b1c42fe230058557f363676469655f2ec69a02fc6db636adb7f6eefdac170110**。API从真实训练detail取值与请求逐项对比；未重置Adam/RNG/游标，未修改恒定LR/warmup/Batch或40k训练预算。

重载前后作业身份核验：006 **eaebd419d542** wrapperPID213353/start363195365，Radio **6c6e74ee73ef** wrapperPID241241/start363385474，均running且parallel_environments仍2；原runner环境worker213354/213355及241242/241243记录未变化，四个env日志持续。006两个stage_diagnostics各4有效/0成功/0无效，合计**8有效/0成功/8失败、剩2**，不以MCP完整任务null代替阶段成绩；Radio两个日志均已连接策略，未读取到完成成绩。A100 GPU2原5580/PID28242/start1462306397、5582/PID82063/start1462488667均ready；未新增推理，GPU3仍只有009原训练，不触碰A100GPU0/1、Ada及其他用户。00612k依赖继续evaluating，9k仍低优先级待空闲且有趋势价值后补，不抢占当前评估或00925k。

收尾回读：Radio6c6e74ee73ef在本轮记录期间自然complete，原job/PID不变，原生native_metrics已有2有效，0成功；未中断或重跑。006仍running，不能把其完整任务native_metrics空列表当阶段0有效。009计划仍为25k/30k waiting_checkpoint、40k人工review，last_error=null；没有额外派发Radio或9k。

后续由既有依赖机制等待25k发布及一张4090双环境资源；30k保持顺序，40k与是否停止追加须看25/30k证据，不自动停止训练或无限加回合。本轮不等待长任务终态。main未创建分支；.git只读且git-lfs首次status尝试写临时文件失败，未更改权限/配置或重复排查，代码/计划/记录已保存在工作区，**未提交或推送**，他人MCP/报告改动保留。

### v065 2026-12-03 16:14：两张4090双环境实跑，A100独立推理

单一执行者Codex /root，计划[plan-v065.json](workflow/plan-v065.json)，main基线0964799。本轮8765/SSH正常，保留workspace-write，不调整权限。科研归属沿用rg-v00-stage/rg-8c5307b6-e4d7-4a21-82dd-db254e5bd25a与rg-v00-lr/rg-v00-lr-009-low；Radio工程沿用rg-eng-eval/rg-eng-lifecycle。research-graph revision58已核对；其现有links不支持eval类型，归属保存在计划/记录，不伪称已绑定图谱。

| 计划阶段 | 实际状态、回执及证据 |
| --- | --- |
| 实时作业及资源核对 | services/options/jobs/inference/auto-evaluation HTTP200；A100 SSH正常。A100GPU2仅006推理6736MiB，启动Radio前74376MiB空余；GPU3为009训练PID3909103/36258MiB。GPU0/1其他用户PID3610545、Ada和4090其他项目均保留。4090GPU1旧5581停止后launch/options实际空余42952MiB（>=32768），随后才提交双环境。4090 /nvme3余1.5TiB，A100余335GiB，未删除权重 |
| 保留00612k双环境开门评估 | 原自动依赖a26530feda318aa7ba7148c4实际evaluating、job **eaebd419d542** running，wrapper PID213353；runner记录两个worker PID213354/213355，各独立env01/env02日志，4090GPU0双环境、5+5有效预算。16:14直接读stage_diagnostics：各3有效/0成功/0无效，合计**6有效、0成功、6失败、0无效、剩4**，均stage_timeout858步；不使用完整任务null指标推断阶段结果。seed42/44/46与43/45/47已完成，后续48–51；认证episode8180、开门task040_8f4e844fcf43、registry ec1889ef…、bundle bfe42804…、原任务语言、TE on RTC off、录像24。A100GPU2服务172.28.62.17:5580/PID28242 ready，12k SHA **3ae44d61181915d50472a6c263509d3041bc8fc1cac12d3df61c43557ed39967**。不重启、不重复评估 |
| Radio正确任务语言双环境对照 | 旧job3c3f2993f3df已complete，原生结果1有效/0成功、3225步timeout，保留全部证据。实时查无5581依赖后POST inference/stop HTTP202，回读PID121089/5581 **stopped**。A100官方150k已存在且SHA cd97a22f…与旧批一致，无需传输。inference preview HTTP200；首次start被源码未同步门禁拒绝，无副作用；经已有training/sync一次成功（digest5c3c16e5a9ad2c59b6e4802b4b58a2a75da18ef34a02801ba4390ddbe85fd6d8），保留009冻结快照及已有006推理，再对账5582无服务后提交start HTTP202，实际PID **82063**、start_ticks1462488667、A100GPU2、**172.28.62.17:5582**，ready且从4090访问healthz HTTP200。正式双环境launch/preview HTTP200后提交现有pipeline radio-task-language-20261203-v065 HTTP202，真实评估job **6c6e74ee73ef** running、wrapper PID **241241**，两个worker **241242/241243**，4090GPU1两环境各1回合。env01日志seed42→实例301，env02 seed43→302；尚在场景加载，**暂无完成成绩**，不计为0/2失败。输出train_official/step150000/eval/task000/eval003；总预算仅2有效，不自动扩10 |
| 恢复00925k依赖并登记后续审阅 | **局部未完成**：正式POST auto-evaluation传原run及steps[25000,30000,40000]/10有效/full/seed42/inferenceGPU3，实际HTTP400“该训练已有自动评估计划；不能静默覆盖”。原b12f4dfc81796727de622570仍review，25k无pipeline/evaluation ID，当前权重未发布。源代码确认register按run唯一且禁止修改，review无pipeline只可回挂已完成结果，不重新派发；API仅register/cancel，没有重新启用、扩步骤、条件review入口。不能通过换run/删计划/直接改存储或重启工作台绕过。25k仍明确手动preview/start待办；30k40k仅计划待结果审阅，**未实际登记自动依赖**。最小修复方向为原接口显式预览/确认的review重新启用及步骤追加，保留旧记录和未知提交防重；本轮不新增调度系统或做无法安全生效的热修改 |
| 空闲后补0069k趋势评估 | 当前两卡均有更高优先级双环境评估，9k不启动、不抢占，保留6k0/10与本批12k趋势证据；待空闲且有解释价值再沿原seed/阶段/语言/协议补10有效 |
| 真实提交与后续依赖交接 | 新增Radio远端推理1、双环境评估1，既有00612k持续推进；4090无本轮模型推理。A100GPU2两服务28242/82063实测6736/6512MiB，合计用13295MiB、余67858MiB；没有与009共卡，不需要用旧瞬时值猜共卡退化。009实际running **24492/40000**、worker_alive=true、PID3909103，最近50步24443–24492 median2.5844秒/mean2.6802秒、lr_used1e-5、峰值36921530368字节；原20k来源/Adam/RNG/游标/预算/参数均未改。此为新仿真初始化期间观测，Radio真实动作请求延迟尚未记录，不虚报延迟/OOM压力验收完成。不等待长评估/训练终态 |

Radio实际语言：**“Turn on the radio receiver that's on the table in the living room.”**。官方原serve入口不显式传任务文本，B1KPolicyWrapper默认“pick up the object and place it on the table”；r1pro和processor配置读取annotation.human.task_description，当前数据meta/tasks.jsonl提供上述Radio文本（metadata SHA8d8222310c3611316c6e5fe822a8dd3c6e552b32bcfddd10870c0672bfb8427c）。这核实了推理默认与语言模态，不能据此声称已追回官方150k训练时每条语言内容。与旧批保持已核对权重SHA、N1.7 ace36d9、实例301/302、seed42/43、TE on RTC off、valid_action_steps16、inference_steps4、录像3步和1.5×human_demo_mean；另有推理设备本机→A100及场景数变化，明确为语言条件对照，不声称轨迹完全配对。

实际提交配置：[远端推理](workflow/radio-language-inference-20261203-v065.json)、[评估pipeline](workflow/radio-language-20261203-v065.json)（inference=null表示复用本轮已ready服务，避免重复加载）。Radio日志：`train_official/step150000/eval/task000/eval003/env01/evaluator.log`、`env02/evaluator.log`及`/nvme3/tmp/memory_vla/web_launch/6c6e74ee73ef.log`；A100推理日志`outputs/shared/web_launch/native-policy-5582.log`。006证据为`train006/continuations/correction001/step012000/eval/task040/eval001/env01|env02/stage_diagnostics.json`与各自evaluator.log。

Git：当前会话.git为只读，git diff/status的LFS过滤器尝试写.git/lfs/tmp时返回read-only file system；未更改Git/LFS配置或提权。计划/请求/task/progress本地已保存，**未提交/推送**；其他会话reports/training/README.md、tests/test_memory_vla_mcp.py、workbench/mcp/README.md修改保留。后续先查两项现有评估结果再提交新任务，00925k依赖未恢复的问题须如实交接。

### v064 2026-12-03 13:39：已接受A100共卡推理排布，当前会话访问权限受阻

类别：006评估仍为科研rg-v00-stage/rg-8c5307b6-e4d7-4a21-82dd-db254e5bd25a；Radio原生入口验证与安全切换为工程rg-eng-eval/rg-eng-lifecycle。单一执行者Codex /root，当前计划[plan-v064.json](workflow/plan-v064.json)，承接用户最新明确授权；无新Agent、分支、调度器或工程代码改动。v063记录已于中断前提交并推送main，HEAD0964799；此前Radio真实提交不能因中断再提交一遍。

| 计划阶段 | 当前事实及未执行原因 |
| --- | --- |
| 恢复访问并核对遗留提交 | 13:35当前权限变为workspace-write/network restricted/approval never，.git只读。Node直连services、launch jobs、A100 inference jobs均connect EPERM 127.0.0.1:8765；SSH A100-WYH为socket Operation not permitted。当前无可用工作台MCP/远程执行工具。此为会话限制，不说明8765服务故障，未重启服务或改监听，不能在本会话自行提权 |
| A100共卡启动0069k推理 | 尚未preview/start，新增推理0。A100源权重完整SHA a73dace7…与9k身份沿用v063已核实证据；新方案直接在A100GPU2加载，故旧4090缺传输配方已非当前阻塞。现在缺少实时GPU进程/空余/峰值预检和API访问，不能冒称门禁拒绝或已共卡启动 |
| 4090GPU0开门10有效回合 | 尚未提交，新增评估0。已固定认证阶段/原语言/seed42–51/TE on RTC off/双环境5×2；依赖远端推理健康、真实请求与>=32GiB仿真余量，当前均待实时核对 |
| Radio安全切换至A100推理 | 当前未切换、未pause/stop，不能宣称本地推理已退出。持久job3c3f2993f3df绑定本地5581/PID121089，wrapper121579/evaluator121583为13:31最后实测。13:35读取本地evaluation.json仍state=running、metrics=null，json目录为空；evaluator.log显示seed42、实际301、已导入场景，约13:32:06健康通过并连接策略。该证据说明已启动并请求到策略，不能证明当前仍活着或回合已完成。受限会话ps看不到这些宿主PID、nvidia-smi驱动不可达，均不当成作业退出或GPU故障；禁止盲停5581或重提交未完成回合 |
| 保护训练与12k25k待办 | 未执行任何训练或依赖变更。13:33最后实测0069671、step_seconds2.28853、PID3697969；00920976、step_seconds2.64971、PID3909103，两者cuda_peak_bytes36921530368、reserved37469814784、lr_used1e-5。仅是历史单点，不冒充本轮共卡基线；恢复访问后从最近指标核对稳定区间。00612k上次waiting_checkpoint、00925k上次review/手动待办，当前状态未知；全部保留 |
| 提交核验与真实状态交接 | 已保存v064计划/task/progress；本轮新增GPU作业0、本地服务停止0、训练操作0。所有实际提交须在8765/SSH恢复后先对账。当前.git只读，普通git status还因LFS尝试写tmp失败；随后关闭可选锁/LFS过滤的只读status与log正常，未修改LFS配置或尝试写Git，v064未提交/推送 |

下一步仍按v064，无需重新确认实验授权：恢复当前执行会话本机网络/SSH及必要Git写权限后，查真实job和端口→记录两训练近期性能与GPU余量→0069k A100GPU2推理及4090GPU0评估→独立推进Radio GPU3远端推理/安全切换。共卡持续吞吐下降约15%以上或OOM优先停新增推理，训练保持。没有真实共卡门禁失败证据，不做试探性代码修复；上轮只定位到local inference/options缺旧job.json，未实施代码改动或重启。

### v063 2026-12-03 13:33：Radio真实启动，0069k资源传输待办

> 当前动作：8765访问已恢复；Radio原生验证实跑中，0069k尚未启动。
> 完成量：新增1项评估已启动；有效回合结果尚未发布，不计成功/失败。
> Agent：Codex /root，单一执行者，server-4090；计划v063；提交前记录3db3a1c。

| 计划阶段 | 实际状态与证据 |
| --- | --- |
| 工作台连接与实时轻量预检 | 已完成连接恢复。13:31 services、launch jobs/pipeline、local inference jobs、auto-evaluation均HTTP200；A100 SSH正常。8765仍为09:37:36启动的PID4109359，没有重启、改监听或设备配置。先前EPERM来自会话网络限制。独立的local inference/options仍因缺少train001/job.json返回400，未宣称所有接口无故障；指定官方权重的preview/start已正常执行 |
| 官方Radio150k当前原生验证 | 13:28:06提交现有pipeline radio-native150k-20261203-seed42-v063，13:28:29产生真实评估job **3c3f2993f3df**，13:31核验running、wrapper PID121579、evaluator PID121583；4090 GPU1（GPU-5c0dd939-b099-8f50-60a4-48f1bab85bb0）。共享推理PID121089 ready、127.0.0.1:5581、6482MiB，评估2252MiB。单环境预算1回合，V0.0/official150k，TE on/RTC off，seed42、public_test索引0已解析实际实例301；日志已导入场景0。尚无原生成绩，不声称完成有效回合 |
| 006纠正9k独立开门评估 | 未启动。A100完整9k manifest确认full_training_state=true、optimizer_step9000，SHA a73dace769812b1a558a93de0db802d45114a5ad6730ec7f9aa09927fc0e3c81，未发现等价评估。4090无该副本，9条现有固定跨机传输配方均不含此checkpoint；按资源规则不shell rsync、不私建配方、不改为共占A100训练卡。待合规传输配方就绪后，沿本计划GPU0优先、加载推理后核实32GiB余量、认证开门/原语言/seed42–51/10有效preview/start |
| 009原20k低学习率修正训练 | 13:33实际running20976/40000、worker_alive=true、GPU3/PID3909103，lr_used=1e-5，64样本/步；原rank0/1游标均epoch2/shard88/offset802。未重启或改参，仍从原20k按已记录2→1弹性策略恢复 |
| 006修正12k开门阶段待评估 | 保留依赖a26530feda318aa7ba7148c4，API实际waiting_checkpoint。006 GPU2/PID3697969实际running9671/12000、worker_alive=true、lr_used=1e-5，未重启或改参；9k不替代12k |
| 修正训练25k完整任务配对评估 | 保留b12f4dfc81796727de622570，API仍review、无新pipeline/evaluation ID；25k完整权重后经preview/start手动执行10有效，不称自动排队 |
| 实际作业核验与执行交接 | 新增真实评估1、推理1；A100 GPU0/1其他用户及Ada均未操作。4090其他项目PID1493945仍在两卡244/6038MiB，未干扰。GPU0余47243MiB，GPU1余33552MiB；本轮Radio仅单环境。4090磁盘余1.5TiB，A100余375GiB，未删除权重。不等待长评估终态，不新增巡检或调度系统 |

Radio输出：[eval002](train_official/step150000/eval/task000/eval002)，实际配置见该目录job.json、evaluation.json、runner.json与[请求](workflow/radio-native-150k-20261203-request.json)。官方权重SHA cd97a22ff74bd91838350e18fe94b48e1902d407f1256f5d48eb20befe277dc3，源码N1.7 ace36d935b376fbf25cd56371e23877b95407c40。复用官方serve_b1k.py与omnigibson.eval.eval，经现有工作台适配入口归档；与90cd38c19337首实例保持索引0/seed42、official_default原指令、TE/RTC、动作/超时/录像设置，未据此宣称轨迹逐位相同或与11月4日等价。归属工程rg-eng-eval/rg-eng-lifecycle保存在计划/进度；当前research-graph不支持eval link，未伪造engineering_run或声称图谱已绑定。

实际日志：`/nvme3/tmp/memory_vla/web_launch/3c3f2993f3df.log`、`train_official/step150000/eval/task000/eval002/evaluator.log`；推理日志`outputs/shared/web_launch/native-policy-5581.log`。先查该job结果再决定是否需要第二实例/扩展；不重复提交同一pipeline。0069k的唯一当前执行障碍是缺少合规跨机权重传输配方，非8765不可访问或历史Radio配置缺失。

### v063 2026-12-03 13:27：工作台访问恢复，Radio预览通过

会话权限已恢复为danger-full-access/network enabled；原8765 PID4109359（09:37:36启动）仍监听127.0.0.1:8765，无重启/配置修改。services、launch jobs/pipeline、A100 inference jobs、research-graph、资源hosts/disks/transfers均HTTP200，SSH A100-WYH正常。先前EPERM属会话网络权限，不能靠重启工作台解决。另有独立接口故障：本地inference/options返回400，缺少本地train001/job.json；这不是8765连接失败，也不影响已通过的官方权重inference/preview。

实时006 GPU2/PID3697969 running9556、009 GPU3/PID3909103 running20834；A100 GPU0/1仍为其他用户PID3610545，两卡各约70.5GiB，未改任何作业。006纠正9k checkpoint_manifest已读回：full_training_state=true，step9000，SHA a73dace769812b1a558a93de0db802d45114a5ad6730ec7f9aa09927fc0e3c81，workbench_job_id为correction001。8765所有评估均complete，pipeline无活动/9k匹配项；未见等价9k评估。4090本地没有9k副本，现有9条固定传输配方不含该checkpoint，故006不能在4090提交；不使用shell rsync、不新增临时配方、不改为共占A100训练卡。

Radio独立推进：官方150k本地权重、源码及环境inference/preview HTTP200；launch/preview（组合启动配置）HTTP200，预览输出train_official/step150000/eval/task000/eval002。锁定V0.0/official、SHA cd97a22f…、GPU1、端口5581、单环境1回合、实例索引0/seed42、official_default与现有对照原语言一致、TE on/RTC off、录像3步、timeout1.5×human_demo_mean。使用既有官方serve_b1k.py与omnigibson.eval.eval，经工作台归档；同实例/seed设置，实际场景ID和运行轨迹仍待日志核对，不能提前称严格等价。配置见[请求](workflow/radio-native-150k-20261203-request.json)，目前仅预览通过，尚未提交。

### v063 2026-12-03 13:24：006 9k与当前Radio原生验证，尚未提交

唯一执行者Codex /root；计划[plan-v063.json](workflow/plan-v063.json)承接v062。类别：006闭环为科研，沿用rg-v00-stage/rg-8c5307b6-e4d7-4a21-82dd-db254e5bd25a；Radio入口验证为工程，沿用rg-eng-eval/rg-eng-lifecycle。没有创建新训练号、工程号或运行ID，图谱尚未通过API更新。本轮新启动评估0、推理0，未提交preview/start，不存在本轮新job/PID/评估日志回执。

| 计划阶段 | 当前事实与后续验收 |
| --- | --- |
| 工作台连接与实时轻量预检 | 13:20–13:22本会话curl8765返回7；Node直连精确返回`connect EPERM 127.0.0.1:8765`。先前SSH同样socket权限失败；当前无可用工作台MCP资源/工具。属本会话访问限制，不能断言8765服务停机，未重启服务/改监听。当前执行策略network restricted、approval never，不能在本会话提升权限。GPU查询现已成功，早先驱动访问失败不能作为当前结论 |
| 006纠正9k独立开门评估 | 尚未启动。用户13:16报告006到9382及9k完整；当前本地无correction001目录，远端完整性/SHA/等价评估/资源传输需API或SSH，均未完成实时核验。已从6k真实job52439c7ad5af读取认证stage task040_8f4e844fcf43、registry ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0、independent、language task/task_description、TE on RTC off、实例0、seed42–51。双环境应5回合/环境合计10，单环境应10；GPU0优先，待可访问后先去重/preview再start |
| 官方Radio150k当前原生验证 | 尚未启动，当前障碍是不能调用工作台及实时preview，并非11月4日历史缺失。已读当前官方150k job90cd38c19337的10有效全超时记录：实例索引0/1对应实际301/302，两env起始seed42/43、stride2，TE on RTC off、timeout1.5×human_demo_mean、video3；SHA cd97a22ff74bd91838350e18fe94b48e1902d407f1256f5d48eb20befe277dc3。旧批official_default指令为“pick up the object and place it on the table”；本地已停止5581原生服务使用task_description真实Radio指令，因此直接复用该入口须标记独立原生验证，不能声称严格配对。已有官方serve_b1k.py/omnigibson.eval.eval入口可追溯，当前可执行性未获新preview核实；只安排1–2有效实例，GPU1优先 |
| 009原20k低学习率修正训练 | 本轮未改、未重启。用户13:16报告20628；v062已验收GPU3/PID3909103、lr_used1e-5和游标推进。本轮因访问限制未实时读取A100，不把旧PID/步数冒充当前实测 |
| 006修正12k开门阶段待评估 | 保留现有依赖a26530feda318aa7ba7148c4及配置，本轮未修改/重新登记；上次waiting_checkpoint，当前状态待API核实。9k不替代12k |
| 修正训练25k完整任务配对评估 | 保留b12f4dfc81796727de622570；上次review且无自动重新激活API，仍为完整25k后经preview/start手动执行的10有效完整任务待办，不声称自动排队 |
| 实际作业核验与执行交接 | 本地计划/task/progress已更新，既有七批结果及全部训练证据保留；本轮未触碰A100 GPU0/1、GPU2/3训练、Ada或其他进程。Git目录为当前会话只读，未提交/推送计划。需要执行环境恢复现有8765/SSH访问或提供可用工作台MCP通道；实验授权已足够，无须重复确认 |

13:22实测4090 GPU0 UUID GPU-49fbbb98-a702-2adb-f148-a55b95f77252，49140MiB总/1228MiB用/47912MiB余（46.79GiB）；GPU1 UUID GPU-5c0dd939-b099-8f50-60a4-48f1bab85bb0，49140MiB总/6188MiB用/42952MiB余（41.95GiB），利用率36%。进程表明确其他项目PID1493945在两卡244/6038MiB，另有桌面进程，全部保留；本会话ps未能读取宿主PID命令行，不能假定所有资源归本任务。/nvme3余1.5TiB、inode用2%，未删权重。余量是加载新推理之前的快照，不能保证加载后双环境>=32GiB；提交前仍须实时检查。

### v062 2026-12-03 白天：访问恢复与实际纠正续训

唯一执行者Codex /root，session 01a23a21-2ca2-7420-bda3-a987ab7c4a38，server-4090控制端，main；计划v062承接v061，旧夜间截止时间不适用。类别科研，主题rg-v00-lr/方案rg-v00-lr-009-low（research-graph revision58实际保存并读回）；RNG定向修复与Radio链路核对属于工程。源码修复提交73bfa35，N1.7 revision ace36d935b376fbf25cd56371e23877b95407c40。完整路径、配置、结果/录像索引及未执行原因见[本轮执行回执](workflow/daytime-20261203.md)。

| 计划阶段 | 实际状态与证据 |
| --- | --- |
| 纠正阶段RNG恢复定向修复 | 首次真实PID3892350在首步前因CUDA RNG列表格式失败，无新更新/权重。35 passed/7 skipped后经既有sync部署，再preview/同job仅重试一次；失败train.log、旧快照与retry_events保留，不另建训练编号 |
| 009原20k低学习率修正训练 | 真实job b1k2026__v0__v00__train009__correction001，attempt2 PID3909103，A100 GPU3，12:44:58远端启动。实际running20020/40000，20001–20020共20步lr_used全部1e-5、每步64样本；Adam537条/max_step20000已恢复。两条原rank游标从epoch2/shard58/offset230均推进至offset870，samples1281280。原20k SHA2501efc…，新冻结源码996c698b…，warmup0/1×8×8=64/保存25k30k40k；明确2→1弹性恢复而非同拓扑严格续训 |
| 006修正12k开门阶段待评估 | 006/correction001 GPU2/PID3697969保留不重启不改参，最终核验8874/12000。现有自动评估plan a26530feda318aa7ba7148c4实际waiting_checkpoint；认证开门、原语言、10有效seed42、TE on/RTC off。未启动评估 |
| 修正训练25k完整任务配对评估 | 已登记b12f4dfc81796727de622570；首次失败后进入review，无pipeline/evaluation ID，现有API不能重新激活。因此25k完整权重发布后待经工作台preview/start，不能称自动排队。10有效/seed42/完整任务/GPU3推理；30k40k按结果决定 |
| 七批既有阶段结果及动作录像索引 | CPU核验完成70有效/0无效：009原20k开门0/10、抓袋0/10、关门3/10、开机0/10；00812k抓袋、00712k开机、0066k开门均0/10。失败均stage_timeout；MCP null保留未记录。ENG028与代表录像索引复用，无新增评估/大规模诊断 |
| 官方Radio150k原生配对核验 | 未启动新回合。现有10有效全超时语言official_default与原生task_description不同；11月4日成功的精确权重/配置/seed/实例未找到，当前入口验收也不匹配。保留证据，不放宽门禁，不重复10回合 |

8765 services、training/inference/eval/依赖/磁盘接口HTTP200，A100 SSH与nvidia-smi正常；未重启8765或改监听。A100 GPU0/1其他用户PID3610545与Ada保留；4090其他项目PID1493945保留，GPU0/1约47/42GiB空余，实际评估前再核实进程与双环境>=32GiB。A100磁盘余399GiB、4090余1.5TiB，未删权重。8033已通过工作台正常停止且无评估依赖；错误append001保留学习率错误对照备注及全部证据。

下一步：006完整12k由现有依赖控制器处理；00925k完整任务10有效回合为明确手动待执行事项，30k/40k按结果决定；若009再次失败，不第二次修复重试。本轮首20步LR/游标验收已完成，不等待长训练结束，不新增轮询脚本/调度功能/ChatGPT自动化。

### v058 06:58(+08:00)生产巡检

06:58(+08:00)有限巡检：008详情及末条指标11173/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T07:03:17+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0658.json。

本地唯一执行者Codex /root，4090控制端，main edeeaa2；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点经8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40；配置以8765 detail configuration和continuation为准；当前指标samples715072，除以step11173为Batch64。设备快照由既有archive生成（2026-12-02T22:54:46.040030+00:00）。保留其他会话未提交代码，退出后由既有timer继续。

### v058 06:53(+08:00)生产巡检

06:53(+08:00)有限巡检：008详情及末条指标11091/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T06:58:32+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0653.json。

本地唯一执行者Codex /root，4090控制端，main a94e407；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点经8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40；配置以8765 detail configuration.request和continuation为准；当前指标samples709824，除以step11091为Batch64。设备快照由既有archive生成（2026-12-02T22:49:41.366135+00:00）。保留其他会话未提交代码，退出后由既有timer继续。

### v058 06:50(+08:00)生产巡检

06:50(+08:00)有限巡检：008详情及末条指标11026/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T06:55:00+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0650.json。

本地唯一执行者Codex /root，4090控制端，main bd5dfa8；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点经8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40；配置以8765 detail configuration.request和continuation为准；当前指标samples705664，除以step11026为Batch64。设备快照由既有archive生成（2026-12-02T22:49:41.366135+00:00）。保留其他会话未提交代码，退出后由既有timer继续。

### v058 06:45(+08:00)生产巡检

06:45(+08:00)有限巡检：008详情及末条指标10946/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T06:50:33+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0645.json。

本地唯一执行者Codex /root，4090控制端，main b8e81e0；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点经8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40；配置以8765 detail configuration.request和continuation为准；当前指标samples700544，除以step10946为Batch64。设备快照由既有archive生成（2026-12-02T22:44:38.267084+00:00）。保留其他会话未提交代码，退出后由既有timer继续。

### v058 06:40(+08:00)生产巡检

06:40(+08:00)有限巡检：008详情及末条指标10858/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-02T22:45:48.083+00:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0640.json。

本地唯一执行者Codex /root，4090控制端，main 7fefd3a；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点经8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40，配置以8765 detail configuration.request和continuation为准；当前指标samples694912，除以step10858为Batch64。设备快照由既有archive生成（2026-12-02T22:39:32.839942+00:00）。仅维护执行记录，保留其他会话未提交代码，既有timer继续。


### v058 06:36(+08:00)生产巡检

06:36(+08:00)有限巡检：008详情及末条指标10777/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T06:41:20.417739+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0636.json。

本地唯一执行者Codex /root，4090控制端，main c8cd27c；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点经8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40，配置以8765 detail configuration.request和continuation为准；当前指标samples689728，除以step10777为Batch64。设备快照由既有archive生成（2026-12-02T22:34:25.946202+00:00）。仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 06:31(+08:00)生产巡检

06:31(+08:00)有限巡检：008详情及末条指标10700/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-02T22:36:57.753+00:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0631.json。

本地唯一执行者Codex /root，4090控制端，main 2ebc08d；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点经8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40，配置以8765 detail configuration.request和continuation为准；当前指标samples684800，除以step10700为Batch64。设备快照由既有archive生成（2026-12-02T22:29:20.502938+00:00）。仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 06:26(+08:00)生产巡检

06:26(+08:00)有限巡检：008详情及末条指标10603/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T06:31:39.693133+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0626.json。

本地唯一执行者Codex /root，4090控制端，main 466eebc；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点经8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40，配置以8765 detail configuration.request和continuation为准。设备快照由既有archive生成（2026-12-02T22:24:16.612217+00:00）。仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 06:22(+08:00)生产巡检

06:22(+08:00)有限巡检：008详情及末条指标10538/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T06:27:55.448342+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0622.json。

本地唯一执行者Codex /root，4090控制端，main a47cc1d；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点经8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40，配置以8765 detail configuration.request和continuation为准。设备快照由既有archive生成（2026-12-02T22:19:10.893223+00:00）。仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 06:18(+08:00)生产巡检

06:18(+08:00)有限巡检：008详情及末条指标10454/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T06:23:12.559064+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0618.json。

本地唯一执行者Codex /root，4090控制端，main 0ce29cd；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40，配置以8765 detail configuration.request和continuation为准。设备快照由既有archive生成（2026-12-02T22:14:06.219904+00:00）。仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 06:14(+08:00)生产巡检

06:14(+08:00)有限巡检：008详情及末条指标10382/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T06:19:06.024968+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0614.json。

本地唯一执行者Codex /root，4090控制端，main 7a9a011；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40，配置以8765 detail configuration.request为准。设备快照由既有archive生成（2026-12-02T22:09:01.017250+00:00）。本轮仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 06:09(+08:00)生产巡检

06:09(+08:00)有限巡检：008详情及末条指标10293/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-02T22:14:20.202+00:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0609.json。

本地唯一执行者Codex /root，4090控制端，main ccfba21；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40，配置以8765 detail configuration.request为准。设备快照由既有archive生成（2026-12-02T22:09:01.017250+00:00）。本轮仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 06:03(+08:00)生产巡检

06:03(+08:00)有限巡检：008详情及末条指标10193/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-02T22:08:47.409+00:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0603.json。

本地唯一执行者Codex /root，4090控制端，main ddbd922；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40，配置以8765 detail configuration.request为准。设备快照由既有archive生成（2026-12-02T22:03:57.132801+00:00）。本轮仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 05:59(+08:00)生产巡检

05:59(+08:00)有限巡检：008详情及末条指标10116/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T06:04:37.786746+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0559.json。

本地唯一执行者Codex /root，4090控制端，main bfbc67c；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40，配置以8765 detail request为准。设备快照由既有archive生成（2026-12-02T21:58:52.247194+00:00）。本轮仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 05:55(+08:00)生产巡检

05:55(+08:00)有限巡检：008实跑10035/12000、末条指标10035，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T06:00:03.483641+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0555.json。

本地唯一执行者Codex /root，4090控制端，main f3689e5；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54及train008绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。冻结源码ace36d935b376fbf25cd56371e23877b95407c40，配置以8765 detail configuration.request为准。设备快照由既有archive生成（2026-12-02T21:53:53.724513+00:00）。本轮仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 05:48(+08:00)生产巡检

05:48(+08:00)有限巡检：008实跑9929/12000、末条指标9929，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T05:53:59.974870+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0548.json。

本地唯一执行者Codex /root，4090控制端，main 2fd5da7；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。设备快照由既有archive生成（2026-12-02T21:48:46.404146+00:00）。本轮仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 05:44(+08:00)生产巡检

05:44(+08:00)有限巡检：008实跑9845/12000、末条指标9845，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T05:49:21.438935+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0544.json。

本地唯一执行者Codex /root，4090控制端，main 82e436f；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。设备快照由既有archive生成（2026-12-02T21:43:43.248760+00:00）。本轮仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 05:39(+08:00)生产巡检

05:39(+08:00)有限巡检：008实跑9766/12000、末条指标9766，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-02T21:44:50.353+00:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0539.json。

本地唯一执行者Codex /root，4090控制端，main 559764c；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。设备快照由既有archive生成（2026-12-02T21:38:37.304308+00:00）。本轮仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 05:34(+08:00)生产巡检

05:34(+08:00)有限巡检：008作业列表快照9665/12000、详情及末条指标9676，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T05:39:59.083991+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0534.json。

本地唯一执行者Codex /root，4090控制端，main 56a90d7；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。设备快照由既有archive生成（2026-12-02T21:33:31.750429+00:00）。本轮仅维护执行记录，保留其他会话未提交代码，既有timer继续。

### v058 05:29(+08:00)生产巡检

05:29(+08:00)有限巡检：008实跑9578/12000、末条指标9578，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T05:34:32.055890+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0529.json。

本地唯一执行者Codex /root，4090控制端，main 2218f2e；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。本轮仅维护执行记录，既有timer继续。

### v058 05:24(+08:00)生产巡检

05:24(+08:00)有限巡检：008实跑9492/12000、末条指标9492，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T05:29:39.891459+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0524.json。

本地唯一执行者Codex /root，4090控制端，main 5dc9710；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估。本轮仅维护执行记录并保留其他会话未提交代码，既有timer继续。

### v058 05:20(+08:00)生产巡检

05:20(+08:00)有限巡检：008实跑9423/12000、末条指标9423，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T05:25:50.853870+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0520.json。

本地唯一执行者Codex /root，4090控制端，main c7bda1a；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估；设备快照由既有archive生成（2026-12-02T21:18:20.877799+00:00）。仅维护执行记录，保留其他会话未提交代码，由既有timer继续。

### v058 05:15(+08:00)生产巡检

05:15(+08:00)有限巡检：008实跑9335/12000、末条指标9335，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T05:20:51.679+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0515.json。

本地唯一执行者Codex /root，4090控制端，main 076c099；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估；设备快照由既有archive生成（2026-12-02T21:13:17.615463+00:00）。仅维护执行记录，保留其他会话未提交代码，由既有timer继续。

### v058 05:11(+08:00)生产巡检

05:11(+08:00)有限巡检：008实跑9254/12000、末条指标9254，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T05:16:30.310963+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0511.json。

本地唯一执行者Codex /root，4090控制端，main bd6f00a；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；全部running节点已通过8765对账，无运行评估；设备快照由既有archive生成（2026-12-02T21:08:11.330742+00:00）。仅维护执行记录，保留其他会话未提交代码，由既有timer继续。

### v058 05:06(+08:00)生产巡检

05:06(+08:00)有限巡检：008实跑9167/12000、末条指标9167，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T05:11:47.220472+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0506.json。

本地唯一执行者Codex /root，4090控制端，main 2e9f38c；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；8765全部running节点已对账，无运行评估；设备快照由既有archive生成（2026-12-02T21:03:05.487020+00:00）。仅维护执行记录，保留其他会话未提交代码，由既有timer继续。

### v058 05:01(+08:00)生产巡检

05:01(+08:00)有限巡检：008实跑9081/12000、末条指标9081，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T05:06:50.742905+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0501.json。

本地唯一执行者Codex /root，4090控制端，main fee2fbf；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；8765全部running节点已对账，无运行评估；设备快照由既有archive生成（2026-12-02T20:58:03.025824+00:00）。仅维护执行记录，保留其他会话未提交代码，由既有timer继续。

### v058 04:53(+08:00)生产巡检

04:53(+08:00)有限巡检：008实跑8948/12000、末条指标8948，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k/12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T04:58:49.138095+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0453.json。

本地唯一执行者Codex /root，4090控制端，main 21a01f8；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；8765全部running节点已对账，无运行评估；设备快照由既有archive生成（2026-12-02T20:53:01.701213+00:00）。仅维护执行记录，保留其他会话未提交代码，由既有timer继续。

### v058 04:46(+08:00)生产巡检

04:46(+08:00)有限巡检：008作业快照8816/12000、末条指标8817，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k/12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T04:51:15+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0446.json。

本地唯一执行者Codex /root，4090控制端，main 8948817；类别科研，主题rg-v00-stage、抓袋方案rg-v00-stage-bag，图谱revision54绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；8765全部running节点已对账，无运行评估；设备快照由既有archive生成（04:42:55+08:00），巡检使用实时8765另行核对。只维护执行记录，保留其他会话未提交代码，有限巡检后由既有timer继续。

### v058 04:38(+08:00)生产巡检

04:38(+08:00)有限巡检：008实跑8679/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k/12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T04:43:42+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0438.json。

本地唯一执行者Codex /root，4090控制端，main 444032c；类别科研，主题rg-v00-stage、抓袋方案rg-v00-stage-bag，图谱revision54绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；8765全部running节点已对账，无运行评估；设备快照由既有archive生成（04:37:50+08:00）。本轮仅维护执行记录，保留其他会话未提交代码。

### v058 04:32(+08:00)生产巡检

04:32(+08:00)有限巡检：008实跑8567/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k/12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T04:37:20+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0432.json。

本地唯一执行者Codex /root，4090控制端，main 75a3698；类别科研，主题rg-v00-stage、抓袋方案rg-v00-stage-bag，图谱revision54绑定已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；8765全部running节点已对账，无运行评估；设备快照由既有archive生成（04:27:42+08:00），仅维护执行记录并保留其他会话未提交代码。

### v058 04:28(+08:00)生产巡检

04:28(+08:00)有限巡检：008实跑8488/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k/12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T04:33:24+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0428.json。

本地唯一执行者Codex /root，4090控制端，main 8c2c801；类别科研，主题rg-v00-stage、抓袋方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；8765全部running节点已对账，无运行评估；设备快照由既有archive生成（04:27:42+08:00），仅维护执行记录并保留其他会话未提交代码。

### v058 04:24(+08:00)生产巡检

04:24(+08:00)有限巡检：008实跑8405/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k/12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T04:29:04+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0424.json。

本地唯一执行者Codex /root，4090控制端，main ec8d2e5；类别科研，主题rg-v00-stage、抓袋方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；8765全部running节点已对账，无运行评估；设备快照由既有archive生成（04:22:35+08:00），仅维护执行记录并保留其他会话未提交代码。

### v058 04:14(+08:00)生产巡检

04:14(+08:00)有限巡检：008实跑8241/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k/12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T04:19:14+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0414.json。

本地唯一执行者Codex /root，4090控制端，main ae11a95；科研主题rg-v00-stage、抓袋方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；通过8765核对全部running节点，仅维护执行记录并保留其他会话未提交代码。

### v058 04:09(+08:00)生产巡检

04:09(+08:00)有限巡检：008实跑8160/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k/12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T04:14:37+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0409.json。

本地唯一执行者Codex /root，4090控制端，main 38848c4；科研主题rg-v00-stage、抓袋方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；通过8765核对全部running节点，仅维护执行记录并保留其他会话未提交代码。

### v058 04:04(+08:00)生产巡检

04:04(+08:00)有限巡检：008实跑8066/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k/12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T04:09:04+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0404.json。

本地唯一执行者Codex /root，4090控制端，main f10e82e；科研主题rg-v00-stage、抓袋方案rg-v00-stage-bag，图谱revision54已核对。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；仅通过8765只读对账，保留其他会话未提交代码。

### v058 04:00(+08:00)生产巡检

04:00(+08:00)有限巡检：008实跑8000/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k/12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T04:05:30+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0400.json。

本地唯一执行者Codex /root，4090控制端，main ce26ca2；科研主题rg-v00-stage、抓袋方案rg-v00-stage-bag沿用。真实job b1k2026__v0__v00__train008 / A100 GPU0 / 原train008输出；通过8765核对全部running节点，仅维护执行记录。

### v058 03:56(+08:00)生产巡检

03:56(+08:00)有限巡检：008实跑7925/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k/12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T04:01:11+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0356.json。

本地唯一执行者Codex /root，4090控制端，main 3c0c9a6；科研主题rg-v00-stage、抓袋方案rg-v00-stage-bag沿用。通过8765核对全部running节点及实际job归属；本轮继续原作业，不启动依赖未满足的评估。

### v058 03:50(+08:00)生产巡检

03:50(+08:00)有限巡检：008实跑7818/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，首50步均1e-5；9k/12k未发布。原20k开机4f069ed91379已complete，成功0/有效10、无效0，十条记录均stage_timeout534步；四阶段开门0/10、抓袋0/10、关门3/10、开机0/10，均未人工视频复核。全部原20k评估终态且无活动依赖后，经8765停止8033/PID2661336，复查stopped，A100 GPU3显存13519→6777MiB；8034旧30k服务未操作。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T03:55:07+08:00。本轮GPU提交/工程修复0，释放本批推理服务1；证据：reports/training/night-20261203/patrol-0350.json。

本地唯一执行者Codex /root，4090控制端，main d83b332；科研主题rg-v00-stage、抓袋方案rg-v00-stage-bag沿用。通过8765核对全部running节点及真实作业归属；原20k四项10回合物理计数已齐，人工视频复核未做。其他会话未提交代码保持原状。

### v058 03:45(+08:00)生产巡检

03:45(+08:00)有限巡检：008实跑7736/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，成功0/有效9、无效0、剩余1；录像10文件不等于10条有效记录，未人工视频复核。8033 ready/PID2661336/A100 GPU3仍有开机依赖，保留；8034旧30k服务未操作。已完成开门0/10、抓袋0/10、关门3/10复用。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T03:50:44+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0345.json。

本地唯一执行者Codex /root，4090控制端，main 63b7f7d；科研主题rg-v00-stage、抓袋方案rg-v00-stage-bag沿用。全部running节点已通过8765对账，继续原job与输出；无新增GPU提交，无工程修复。其他会话未提交代码保持原状。

### v058 03:41(+08:00)生产巡检

03:41(+08:00)有限巡检：008实跑7658/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，成功0/有效8、无效0、剩余2，未人工视频复核。8033 ready/PID2661336/A100 GPU3仍有开机依赖，保留；8034旧30k服务未操作。已完成开门0/10、抓袋0/10、关门3/10复用。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T03:46:07.760123+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0341.json。

唯一执行者Codex /root；4090控制端/main 17e9fce；科研主题rg-v00-stage，008方案rg-v00-stage-bag。通过8765核对全部running节点、PID、lr_used、Batch及checkpoint。本轮仅只读巡检和记录，保留其他会话代码；有限退出后由既有timer继续。

### v058 03:37(+08:00)生产巡检

03:37(+08:00)有限巡检：008实跑7589/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，成功0/有效8、无效0、剩余2；seed42–49均stage_timeout534步，未人工视频复核。8033 ready/PID2661336/A100 GPU3仍有开机依赖，保留；8034旧30k服务未操作。已完成开门0/10、抓袋0/10、关门3/10复用。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T03:42:16.570096+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0337.json。

唯一执行者Codex /root；4090控制端/main 54d34f7；科研主题rg-v00-stage，008方案rg-v00-stage-bag。实际job与输出归属见本轮证据；设备归档快照2026-12-02T19:36:50.787062+00:00。本轮仅只读巡检和记录，保留其他会话代码；有限退出后由既有timer继续。

### v058 03:33(+08:00)生产巡检

03:33(+08:00)有限巡检：008实跑7526/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，成功0/有效6、无效0、剩余4；seed42–47均stage_timeout534步，未人工视频复核。8033 ready/PID2661336/A100 GPU3仍有开机依赖，保留；8034旧30k服务未操作。已完成开门0/10、抓袋0/10、关门3/10复用。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T03:38:36.124401+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0333.json。

唯一执行者Codex /root；4090控制端/main a0820da；科研主题rg-v00-stage，008方案rg-v00-stage-bag。实际job与输出归属见本轮证据；设备归档快照2026-12-02T19:31:50.607860+00:00。本轮仅只读巡检和记录，保留其他会话代码；有限退出后由既有timer继续。

### v058 03:27(+08:00)生产巡检

03:27(+08:00)有限巡检：008实跑7420/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，成功0/有效4、无效0、剩余6；seed42–45均stage_timeout534步，未人工视频复核。8033 ready/PID2661336/A100 GPU3仍有开机依赖，保留；8034旧30k服务未操作。已完成开门0/10、抓袋0/10、关门3/10复用。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T03:33:00+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0327.json。

唯一执行者Codex /root，4090控制端/main a7bae44；科研主题rg-v00-stage、008方案rg-v00-stage-bag。实际job/输出归属见本轮证据；本轮仅执行只读巡检和记录，沿用已验收链路与首50步证据。真实设备归档快照2026-12-02T19:26:46.309916+00:00。保留其他会话未提交代码，原子更新回执后有限退出，由既有timer继续。

### v058 03:18(+08:00)生产巡检

03:18(+08:00)有限巡检：008实跑7241/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，成功0/有效2（seed42/43各stage_timeout534步）、无效0、剩余8；阶段结果未人工视频复核。8033 ready/PID2661336/A100 GPU3仍有该评估依赖，保留。已完成开门0/10、抓袋0/10、关门3/10复用。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k waiting，retry_at=2026-12-03T03:23:00+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0318.json及同名.md。

本地唯一执行者Codex /root；类别科研，主题rg-v00-stage，008方案rg-v00-stage-bag；main 451aefe。通过8765对账全部running、真实PID、lr_used、Batch及checkpoint；仅维护本轮执行记录，保留其他会话代码，有限巡检后由既有timer继续。

### v058 03:11(+08:00)生产巡检

03:11(+08:00)有限巡检：008实跑7118/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，已记录0/计划10有效、无效0，输出train009/step020000/eval/task040/eval006；8033 ready/PID2661336/A100 GPU3仍有该评估依赖，保留。已完成开门0/10、抓袋0/10、关门3/10复用，阶段结果未人工视频复核。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k waiting，retry_at=2026-12-03T03:16:00+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0311.json及同名.md。

本地唯一执行者Codex /root；类别科研，主题rg-v00-stage，008方案rg-v00-stage-bag。main c58a113；只读对账全部running、真实PID、lr_used、Batch和checkpoint；仅维护执行记录，保留其他会话代码，有限巡检后交给既有timer。

### v058 03:05(+08:00)生产巡检

03:05(+08:00)有限巡检：008实跑7030/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，已记录0/计划10、无效0，输出train009/step020000/eval/task040/eval006；8033 ready/PID2661336/A100 GPU3仍有该评估依赖，保留服务。已完成开门0/10、抓袋0/10、关门3/10及旧30k结果复用，均不重跑；阶段结果未人工视频复核。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k waiting，retry_at=2026-12-03T03:11:00+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0305.json及同名.md。

本地唯一执行者Codex /root；类别科研，主题rg-v00-stage，008方案rg-v00-stage-bag。通过8765核对全部running节点、真实PID、配置和checkpoint；本轮仅维护执行记录，保留其他会话未提交代码，有限巡检后交给既有timer。

### v058 02:59(+08:00)生产巡检

02:59(+08:00)有限巡检：原20k关门7e25517e0311已complete，成功3/有效10、无效0（7次stage_timeout）；开门ce825e6e0099已complete，成功0/有效10、无效0（10次stage_timeout），均未人工视频复核。关门释放两会话后，沿原20k SHA与认证开机task040_b57d225aa65a请求，先落盘意图并通过8765 preview，核对2×5=10预算后仅start一次；真实job4f069ed91379/PID3762784/4090 GPU1双环境，输出train009/step020000/eval/task040/eval006，running，已记录0/计划10。本轮GPU提交1、工程修复0。008实跑6926/12000，PID2887761、worker_alive=true、实际lr_used1e-5、Batch1×8×8=64，前50步全1e-5，9k/12k未发布；eval008-12k waiting，retry_at=2026-12-03T03:05:00+08:00。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked不解锁。证据：reports/training/night-20261203/patrol-0259.json及同名.md。

本地唯一执行者Codex /root；类别科研，主题rg-v00-stage，008方案rg-v00-stage-bag。开机沿用009原20k checkpoint谱系与已验收阶段评估能力，提交请求/preview/真实回执在outputs/shared/night-coordinator/night-20261203/eval20-switch*.json。仅维护执行记录；退出后由既有timer继续。

### v058 02:47(+08:00)生产巡检

02:47(+08:00)有限巡检：008实跑6703/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效6（六次stage_timeout），关门7e25517e0311成功2/有效8（六次stage_timeout），均无效0、分别余4/2且仍running，未人工视频复核。8033四会话配额仍被两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:51:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0247.md及.json。

本地唯一执行者Codex /root，main afa4768；类别科研，沿用主题rg-v00-stage及抓袋方案rg-v00-stage-bag。开门PID3709502/GPU0/eval004，关门PID3709688/GPU1/eval005；checkpoint、输出与作业归属已由8765核对。本轮仅维护执行记录，保留其他会话未提交代码，退出后交给既有timer。

### v058 02:42(+08:00)生产巡检

02:42(+08:00)有限巡检：008实跑6610/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效6（六次stage_timeout），关门7e25517e0311成功2/有效7（五次stage_timeout），均无效0、分别余4/3且仍running，未人工视频复核。8033四会话配额仍被两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:46:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0242.md及.json。

本地唯一执行者Codex /root，main a60c70c；类别科研，沿用主题rg-v00-stage及抓袋方案rg-v00-stage-bag。开门PID3709502/GPU0/eval004，关门PID3709688/GPU1/eval005；作业归属、输出、checkpoint及设备证据来自8765。本轮仅维护执行记录，保留其他会话未提交代码，退出后交给既有timer。

### v058 02:37(+08:00)生产巡检

02:37(+08:00)有限巡检：008实跑6520/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效4（四次stage_timeout），关门7e25517e0311成功2/有效6（四次stage_timeout），均无效0、分别余6/4且仍running，未人工视频复核。8033四会话配额仍被两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:41:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0237.md及.json。

本地唯一执行者Codex /root，main 479d02c；类别科研，沿用主题rg-v00-stage及抓袋方案rg-v00-stage-bag。开门PID3709502/GPU0/eval004，关门PID3709688/GPU1/eval005；作业归属、输出、checkpoint及设备证据来自8765。本轮仅维护执行记录，保留其他会话未提交代码，退出后交给既有timer。

### v058 02:30(+08:00)生产巡检

02:30(+08:00)有限巡检：008实跑6409/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效4（四次stage_timeout），关门7e25517e0311成功1/有效4（三次stage_timeout），均无效0、各余6且仍running，未人工视频复核。8033四会话配额仍被两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:37:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0230.md及.json。

本地唯一执行者Codex /root，main a8e31a0；类别科研，沿用主题rg-v00-stage及抓袋方案rg-v00-stage-bag。作业归属、输出、checkpoint及设备证据来自8765；仅维护执行记录，保留其他会话未提交代码。退出后交给既有timer。

# Plan v056 — Train009 追加训练 20000→40000（2026-12-02）

> 当前动作：Train009 append001 已通过追加阶段 preview 并提交，正在双 A100 0/1 上从累计 step20000 向 step40000 运行；严格“续跑训练”按钮对已完成作业按设计不可用，应使用同一训练记录的“追加训练”入口。
> Agent Session：Codex /root；控制端 4090，训练端 A100；计划文件：[workflow/plan-v056.json](workflow/plan-v056.json)。

| 节点 | 状态 | 实测记录 |
| --- | --- | --- |
| Train009 身份与断点核对 | 已完成 | 正式记录 `b1k2026__v0__v00__train009` 已退出并完成 step020000；父 checkpoint `/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint`，SHA `2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8`；原配方为双 A100、`2×8×4=64`、Task40、stride1/global_random、seed42。 |
| 追加阶段 preview | 已完成 | `/api/training/resume` preview 通过；`additional_steps=20000`、目标累计40000、LR `1e-4`、Cosine、warmup `0.05`、Adam/RNG/采样游标 retain、每5000累计步保存；生成 `workflow/train009-append001-preview.json`。 |
| Train009 append001 实际提交 | 已提交并运行 | 作业 `b1k2026__v0__v00__train009__append001`，PID `2035587`，输出 `train009/continuations/append001`；启动回执见 `workflow/train009-append001-start.json`。 |
| 首个真实更新 | 已核实 | 实时 detail 从 starting 进入 running；最近快照 step `20045/40000`，worker_alive=true，双 A100 GPU0/1；step20045 已有训练更新，rank0 step耗时约1.76s，峰值显存约40.4GiB。 |
| 后续监控与归档 | 进行中 | 追加阶段仍在运行；需终态确认 step40000、完整 checkpoint/hash、additional_events 与自动报告后再标记完成。原 train009 step020000 及其他作业保持不变。 |

2026-12-02 path correction: official GR00T N1.7 150000-step evaluations now resolve under train_official/step150000. Runtime identity remains model_role=official; no Train010 or fabricated local training run is created.

## Official Radio inference registration (2026-12-02, plan v054)

The A100 device configuration now points to `/nvme3/projects/memory_vla/outputs/official-radio-checkpoint/turning_on_radio_GR00T-checkpoint-150000` with SHA256 `cd97a22ff74bd91838350e18fe94b48e1902d407f1256f5d48eb20befe277dc3`. The remote directory and `config.json` were verified present; the registered lineage is `V0/V0.0/train_official/step150000`, while the runtime request remains `model_role=official`, Task0, `task_description`, Temporal Ensemble on, RTC off. After the existing A100 source sync (`ac79ff37d1f56fc383aeb23d16a532292eacbf56df0a31c85867e5efb70734ac`), the 8765 service was reloaded with `KillMode=process`; existing evaluation workers were preserved. `GET /api/inference/options?device=a100&benchmark=b1k2026` now exposes the official entry and the four-session `connection-v1` capacity. No official inference service or evaluation was started in this step; the user may select the first `官方 Radio 权重` entry and start it on A100 GPU3.

## Plan v053 — 夜间科研训练与自动评估（2026-12-02）

> 当前动作：Train009 正式训练与 Train007 append001 Step12000 阶段闭环并行运行；不创建 Train010，不提前做 GPU2 续训决定。

| 节点 | 状态 | 实测记录 |
| --- | --- | --- |
| 工作台同步与回归 | 已完成 | 当前 main 已核对用户指定提交；新增回归 6 passed。A100 B1K-2026 源码通过 `/api/training/sync` 发布，未停止训练、推理或仿真 worker。为远端推理解析补充真实 checkpoint scope 传播，修复仅限适配层并已重新同步。 |
| Train009 工程预检 | 已完成 | `b1k2026__v0__v00__train009__preflight001`，双 A100 0/1、global_random、stride1、seed42、effective batch64；暂停/严格恢复后完成 step100。有效 anchors 580495、consumed decisions 6400，rank 无重复与参数更新证据齐全。 |
| Train009 正式训练 | 运行中 | `b1k2026__v0__v00__train009`，GPU0/1，自动评估计划 `8b983ec10e76785cd9e58aab`（5000/10000/15000/20000，各10回合，full，seed42）。最近工作台实测 step 约1257/20000，state=running；尚无正式 checkpoint 终态评估结果。 |
| Train007 append001 Step12000 补评估 | 运行中 | 权重 SHA `8f7fd3b27c7df4683a2f9a3903b1106188c66f6a7f38cc2a4a62a670e99ae975`，真实阶段 `task040_b57d225aa65a`（turn on switch），推理 GPU2/PID45023/8034；工作台 job `3b7369b388c5`，双4090 GPU0、实例0/0、每环境5回合。当前每环境已完成1/5有效回合，均 `stage_timeout`、成功0；录像已保留，剩余回合仍运行。 |
| GPU2 续训门禁 | 暂不决策 | 12000步评估尚未达到10个有效回合，禁止按部分结果续训；GPU2 推理服务保持运行。Train006/Train008 无已核实12000步权重，6000步专项既有0/10对照不重复评估。 |

阶段评估输出：`train007/continuations/append001/step012000/eval/task040/eval001/`；当前结果仅为真实中间进度，不计为最终10回合结论。Train009 与评估队列均持久化，资源不足时沿用工作台排队规则。

## Plan v050 — 用户指定train008 / A100 GPU0（2026-12-01）

> 当前动作：正式train008已实跑25/6000（最近API快照），累计消费1600样本，分片0→1，梯度有限；队列与两分钟巡检持续监管。
> 身份：V_0_0 / b1k2026__v0__v00__train008；GPU0 UUID GPU-182f3808-2eaa-8d68-36cf-47cc6a008d70；seed沿用实际train007的42，不引入新种子。
> 配置：workflow/bag-grasp-preflight.json、bag-grasp-training.json；6000步、1×micro8×accum8=64，抓袋task040_1967bff4ce71、原任务语言、stride1，其余原科学条件保留。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 抓袋编号资源与统一种子锁定 | 已完成 | 用户已指定008与GPU0；随机种子继承train007/后端原配方42。上次将“统一seed未冻结”作为额外审批条件造成等待，本次更正并明确记录；以后改变seed才属新科学选择。 |
| 抓袋历史工程清理与单卡入口验收 | 已完成 | 旧008__preflight001只有120步工程性能记录、无checkpoint、worker已退出。原delete preview仅列出train008/preflight001，摘要a12e5628...；14:37:59确认永久删除，无法恢复目录，保留审计证据ZIP和workflow/bag-grasp-legacy008-cleanup.json回执。GPU0/8068原推理PID3433784经原stop停止，实际GPU0降至35MiB。失败回归确认单卡正式校验仅容许stride8；最小修正B1K2026单卡阶段配方准入及预检一致校验，不改训练worker/模型/采样器/公共框架。42项通过、1依赖跳过、3subtests通过。原sync发布digest e2628b484ab649764b6467f348bf84322d3fa95f81465d80823492f17cc36c49。 |
| 抓袋实际配方与严格恢复预检 | 严格恢复完成4/4，阶段验证运行中 | 实际job b1k2026__v0__v00__train008__preflight002，原队列PID646489，输出train008/preflight002。batch1×8×8=64，recipe_sha256 81e983492166ec6b8dc9593649ae324535538129b1a283ee0937cef40f7f6306；实际数据68665窗口、68分片。完整暂停2，rank0恢复537项optimizer entries/step2、scheduler epoch2及RNG/采样cursor offset128后，实际更新至4/256样本。step4 SHA acfc867cc13ead6a0d2f7c29c69b25a62a17f14249c3973fd429b6ee16de3547；梯度0.328753有限，单步2.414s、26.51samples/s、峰值34.386GiB（仅短预检，非正式吞吐承诺）。阶段固定验证job20261201-145040-ebdd7a40已通过原preview/start在GPU0运行，结果待返回；不把恢复通过替代阶段验证。 |
| 抓袋专项六千步训练 | 正式提交成功 · 0/6000 | 预检最终95样本/19条阶段验证通过，FM1.0591187029735993；验收摘要见workflow/bag-grasp-preflight-acceptance.json。正式preview接受完全匹配的stage_acceptance，recipe f351640dea6759b844b649f179810ae40eab419b229a3edace2a6bd2823f745c，batch1×8×8=64，agent_plan v051/bag-train。首次start因其他会话更新共享task.md而源码门禁拒绝；查jobs无正式作业，确认训练源码无变化，原sync/preview后重试一次成功。实际job b1k2026__v0__v00__train008，queue PID687816，输出train008；submitted绑定回执核对通过，历史submission_pending已由原工作台reconcile保留。保留2000/4000/6000及必要恢复权重，不自行闭环。 |
| 抓袋检查点归档与统一评估交接 | 待开始 | 沿用原验收和统一评估交接要求。 |

正式启动验收：实际step25、state=running、worker_alive=true、error=null；LR used8e-6/next8.333333333333334e-6（6000步的300步warmup），cursor epoch0/shard1/offset597/samples1600，global_gradient_norm0.11741850525140762。最近单步2.589s、24.72samples/s、峰值34.40GiB；只是启动样本，不承诺最终总时长。左右臂及夹爪flow分量均有实际值。远端/nvme3实际剩余317053272064bytes，三保存点预算检查通过；最新巡检14:59:54 error=null。正式6000仍在执行，不报告训练完成或抓取成功。

长期监管沿用已有memory-vla-b1k2026-night-20261201.timer（每120秒，已核对active），只将008纳入现有客户端的进度、固定验证及交接清单；预检通过后原preview/start提交正式训练，不自行闭环。008固定验证只用用户指定GPU0，容量不足等待；2000/4000/6000全部保留，workflow/bag-grasp-handoff.json持续记录实际ID/路径/SHA与报告位置。7项巡检回归通过，包括抓袋阶段不进入闭环、严格绑定checkpoint SHA、验证等待GPU0及终态不漏掉008；无额外GPU测试。下一次检查由既有两分钟timer触发，队列自动监管暂停/恢复；失败按原科学配置留证报告。

## Plan v048 — 抓袋专项训练（2026-12-01 14:26 CST）

> 当前动作：受阻，尚未提交训练预览或GPU预检；等待总调度解决正式编号预留、A100-B UUID与统一seed。
> 完成量：目标设备只读采样预览已完成；正式训练0/6000，GPU预检0，闭环0，检查点0/3。
> 下一步：总调度锁定身份/设备/seed后，先同配方预检并验证严格恢复，再提交正式训练；本Agent只归档与交接，不启动闭环。
> Agent Session：Codex /root（本会话未提供外部Session ID）；控制4090工作台，目标A100单卡。
> 代码版本：接单时main/a093b81；仅新增记录，未修改公共训练框架。
> 配置：workflow/bag-grasp-training-draft.json；证据workflow/bag-grasp-intake-20261201.json。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 抓袋编号资源与统一种子锁定 | 受阻 | train008已有独立历史性能预检train008__preflight001，120步complete，配方是完整任务stride8、micro64；不能认作本次抓袋预检，也不覆盖或直接转正式。实时分配器建议下一号train021，但这是查询结果而非预留，未自行占用。仓库记录没有总调度对A100-B的index/UUID映射和开门/开机统一seed确认；历史seed42仅供参考，未据此冻结本次seed。 |
| 抓袋实际配方与严格恢复预检 | 数据只读预览已完成；GPU预检待开始 | 稳定ID task040_1967bff4ce71，registry ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0；manifest 2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786。stride1抓袋有效训练窗口68665（180/180集），验证7410（19/20集），阶段标注总体199/200；原180/20划分不变，不用训练集补缺失验证标注。execution_verified=false，不冒充训练预检通过。train007实际2×micro8×accum4=64；单卡候选1×8×8=64，保留其余科学参数，需独立匹配凭证。 |
| 抓袋专项六千步训练 | 待开始 · 0/6000 | V_0_0、通用N1.7基座SHA6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d独立初始化，原任务语言、baseline冻结/可训练模块、state dropout0.2、fused AdamW、LR1e-4 cosine/warmup5%、BF16/TF32、stride1；保存2000/4000/6000完整checkpoint并保留必要恢复状态。run_id/GPU/seed未锁定，draft含null故不可提交；无job ID、队列或自动续跑绑定。 |
| 抓袋检查点归档与统一评估交接 | 待开始 · 0/3 | 保存有效窗口/实际覆盖、分部件loss/梯度（臂/夹爪）、速度、固定验证集结果、完整配方及权重SHA。终态核对自动training_report后，交接实际2000/4000/6000的checkpoint ID/绝对路径/SHA，6000优先；其余留学习曲线对照。本Agent不自行闭环或清理权重；抓取成功待统一评估Agent单卡双环境10有效回合验收。 |

14:26工作台A100显存用量GPU0/1/2/3约6777/9613/9613/69479MiB；GPU1/2利用率100/99%，不得把低显存用量当空闲分配。A100 /nvme3剩余125925404672bytes（约117.3GiB），仅快照，不等于本配方容量已验收；未停止其他进程或清理任何资源。v047既有节点/历史作业保留。

## Plan v044 — Task40 stage local acceptance (2026-11-30)

目标设备stage audit与末技能真实GPU工程验收完成，整体PARTIAL。固定传输job9120b5d5fdd233adc213、回传a62fb601aece2c41bee7均complete，两端catalog真实发布。train007__preflight001：原通用N1.7、180/20、stride1、末技能、2×micro8×accum4=64，实际pause2/严格恢复到4，两rank optimizer/scheduler/RNG/cursor与参数更新通过；最终step4 checkpoint SHA87be83136b16c3bf897964efa88254cbc2fb93578905ab09f023a0c7a71f5569。held-out job20261130-213954-c094444f完成20集100锚点；formal train007仅preview通过，没有start或排队提交。

4090原动作重建job20261130-210614-abff1bcf执行3322/3322，但frame0初态已不同：scene_file虚拟底盘yaw≈0，实际demo state[0]≈2.9913，后续开门/抓取/放入真值均未达成。没有认证stage bundle，未启动模型阶段诊断；物理初始化迁移、真实校准与用户参数批准仍阻塞。184项2026/共用Python回归、Node27项和两组隔离Firefox通过（依赖跳过如实记录）。重载检查先遇另一会话train010活动，交付前train011/012仍在运行，未重启8765；保留v043性能节点、所有其他作业与冻结快照。详细实际证据和待办见[14-local-run-results.md](../../../../docs/workbench/b1k2026-stages/14-local-run-results.md)。

## Plan v040 — 单卡与双卡性能预检（2026-11-30）

完成六项真实工程短训共480更新（100/100/100/60/60/60步），全部第50步完整暂停/严格恢复并继续更新。正式Train0056000步及Train001追加9000步均未启动。统一3–34步窗口包含完整Shard周期：单卡16×4、32×2、64×1分别16.042/16.035/18.283decisions/s，峰值36.440/40.525/42.766GiB；单卡64关闭重算16.584decisions/s、显存相同，无明确收益。双卡16×2与32×1分别32.279/32.290decisions/s，峰值每卡42.477/40.544GiB，整体差<0.1%。建议单卡64×1、双卡32×1，保留Gradient Checkpointing；有效Batch64、研究配置不变。数据准备仍为瓶颈，不填充显存、不据短测Loss宣称任务能力。

单卡与双卡性能预检、可复用参数与证据归档、工程产物受保护清理均已完成。六项原始metrics/配方/源码/各Rank恢复hash进入reports/training，最终校验4122份payload与55份历史评估通过；480步全局/模块梯度有限、七个监控模块各Rank有非零更新。专属临时权重经工作台逐项preview/confirm永久清理，证据ZIP/接受凭证保留，详见workflow/a100-performance-cleanup.json。完整比较workflow/a100-performance-notes.md，复用参数workflow/a100-reusable-hardware.json，结构化指标workflow/a100-performance-results.json。GPU0/1其他项目未动，GPU3由原会话释放后才运行双卡。

修复真实工程阻碍：部署manifest补包标记（29项回归通过）；提交前同步拒绝留下pending回执时，仅在同绑定且后端唯一性/作业清单证明不存在后允许重试，保留旧尝试（31项通过）。原生归档支持显式refresh选择工程run，21项归档回归通过；默认不纳入正式实验。GPU0/1其他项目未动，GPU3推理/仿真为另会话任务，保留。

## Latest — plan v038 / Task Progress migration acceptance (2026-11-30)

> 当前动作：两个真实仿真回合已正常封存；评分累计链路工程验收完成，本次推理服务已释放。Agent Session Codex /root，4090工作台及GPU0双环境，A100 GPU3单共享推理服务；保留独立性能预检与其他项目。
> 配置：workflow/task-progress-policy.json、workflow/task-progress-evaluation.json；计划提交8581dba；V_0_0/train001 step6000，SHA a74cb3304218b5cffaeadb59190c999df901b47ed22db24bf9e335af10b20a7b。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 评分口径与历史记录核对 | 已完成 | 2025原始checker与迁移副本blob相同8851047071b98866e51a0d061dcb7f91b280a308；8项ever-check、goal条件与native Q分开。35项Python通过、2项依赖跳过，27项Node通过，隔离Firefox三Benchmark往返/5宽度通过。修复历史null字段导致只读查询重写归档、展示指标definition串用。 |
| 真实仿真评分验收 | 已完成 · 2/2正常封存 | 工作台job35dd9da32a61 complete/returncode0，train001/step006000/eval/task040/eval002；Task40 instances0/1、seed0/1、TE开启、RTC关闭、timeout1.5x，各4857步超时。301得37.5%，302得25%，Q均0、完整成功0/2。301第426步接近台面得25%，457步离开仍25%，2273步首次接近微波炉升至37.5%；302第218步接近微波炉得25%。全部29条事件通过8项逐项OR/分数/单调核对，终态/API一致，无incompatible；两份203帧录像可解码并抽查起始/中段/末段。开门/抓起/放入/启动/加热True分支未覆盖。 |
| 回归与证据归档 | 已完成 · 历史指纹一致，服务已释放 | 终态查询后65份历史训练metadata/评估记录指纹仍为6d3e69b0a9288463a3ccee9785409d867dba551a7897903c805937318b518eb4；基线取于首次查询/schema刷新问题发现之后，原生成绩未回填。详见task-progress-acceptance.md。确认无依赖后工作台停止8033/PID2944681，复查stopped及GPU进程表不含该PID；其他作业保留。不据2回合宣称baseline能力。 |


## Historical — plan v037 / Single and dual A100 performance (2026-11-30)

> 本节为启动时记录；最终结果见顶部plan v040。

> 当前动作：用户授权短程硬件预检，正式Train005及Train001续训仍暂停。Agent Session Codex /root，控制4090工作台、计算A100空闲GPU2/3；GPU0/1其他项目保留。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 资源与配方核对 | 完成 | A100-SXM4-80GB，GPU2/3空闲；CPU可用422GiB、磁盘剩余502GiB。固定通用N1.7、Task40 180/20、Stride8、Batch64、LR1e-4 Cosine、seed42。 |
| 单卡与双卡性能预检 | 进行中 | 首项train005__preflight001，单GPU2/micro16/accum4/GC开启，100步上限，50步自动严格恢复。首次队列导入失败、0训练步；定位为同步遗漏benchmarks包标记，新增真实部署回归后29项通过。经工作台恢复同job，未新建正式训练。 |
| 可复用参数与证据归档 | 待测量 | 不按显存线性推算、不填造吞吐或显存数据。 |
| 工程产物受保护清理 | 待终态证据 | 先归档后走现有preview/confirm接口；历史结果不动。 |


## Latest — plan v036 / Stride and additive-training framework (2026-11-30)

> 当前动作：实现与CPU/浏览器验收完成，按最新用户要求暂停；GPU预检和训练等待新授权。
> Agent Session：Codex /root；机器：4090工作台、A100 CPU审计；授权计划提交658a40b。
> 新训练0、排队0、GPU预检0；Train005正式0/6000；Train001未追加。旧实验记录保留。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 代码与身份核对 | 已完成 | V_0_0/train005、Train001实际配方及固定上游ace36d9；无新分支。 |
| Observation Stride框架 | 已完成 | stride1/2/4/8、phase0；原生随机分片及连续action16保留；stride1原生数组一致。 |
| 追加训练框架 | CPU验收完成 | strict与additional独立，保留模型/Adam/RNG/cursor，显式阶段LR/scheduler，独立目录/工作台ID/父谱系。Train001预留9000步，LR/scheduler未定。 |
| 工作台适配与回归 | 已上线并验收 | 105项定向Python、26项Node及隔离Firefox通过；线上只读核对默认stride1、硬件编辑、追加9000/空LR及1440/390布局。额外旧清理测试3失败在原代码同样复现，见验收记录。 |
| CPU采样覆盖审计 | 已完成 | 180条583195原始帧；stride1有效580495/567shards；stride8有效72645/71shards，首轮覆盖100%，同轮跨卡重复0；384000decisions=5.285980等效Epoch；无可靠阶段标签。 |
| 两A100吞吐预检 | 暂停；未执行 | 8×4、16×2、32×1均Batch64，未实测显存/吞吐，未选硬件赢家。 |
| 严格恢复验收 | 暂停；未执行 | CPU游标和Adam状态/调度器回归通过；GR00T DDP验收待授权。 |
| Train005正式启动 | 暂停；未执行 | 无job ID、无队列、不自动派发。 |
| 日志验证与自动归档 | 框架完成 | 接现有归档timer；无Train005训练/验证/闭环结果。 |

详细记录：[train005/framework-acceptance.md](train005/framework-acceptance.md)；审计：[train005/cpu-sampling-audit.json](train005/cpu-sampling-audit.json)。本节覆盖v035自动启动授权；下文旧阶段仅作为历史证据。

## Historical — plan v031 / deterministic prefetch repair (2026-11-30)

> 当前动作：性能修复已验收，训练04从step356严格续跑，最近实测step438/6000且运行正常；四rank均已跨分片，原训练科学参数和预算不变。
> Agent Session：Codex / root；控制4090、训练及数据验收A100。
> 配置：原train004科学参数不变；原冻结快照16de64c...保留。计划提交977ca47。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 训练04完整断点暂停 | 已完成 | 工作台stop_after_step356；正式checkpoint为train004/step000356/checkpoint，四rank RNG和dataset_state、optimizer、scheduler均存在，训练进程已退出。 |
| 隔离进程分片预取修复 | 已完成 | spawned CPU进程，每rank最多预取下一片；保留cursor-v1和原种子。15项预取/像素校验回归通过；完整选择88通过7跳过。原生CPU首测暴露已缓存decoder句柄跨进程失效，添加失败回归后修复为子进程清空缓存重新打开；像素digest修正为比较真实PIL图像内容。源码1b368da/bd3bc83。 |
| 预取与严格恢复验收 | 已完成 | 真实N1.7处理器，从rank0 step356游标读取637样本并跨片，图像/状态/动作/顺序/最终cursor完全相同，训练RNG不变，样本摘要9e5cfe8f...。模拟45秒计算重叠后换片等待41.10秒→0.631秒；实际四rank优化器537项、scheduler step356、cursor均恢复并继续更新。完整checkpoint摘要a0a9f919...。见workflow/train004-prefetch-data-proof.json。 |
| 原训练04工程续跑 | 已恢复 · 376/6000 | source-bound preview/start确认step356、engineering_revision=true、discarded_unsaved_steps=0；同job launcher822482、四rank822490..822493，冻结快照6650dee7...。各rank537个optimizer条目、optimizer/scheduler step356，cursor samples5696及offset与原checkpoint一致；实际继续更新，LR1e-5。见workflow/train004-prefetch-resume-receipt.json。 |
| 跨分片吞吐复核 | 已完成 · 64步跨四rank分片 | 同作业同推理共卡条件：修复前157..356共200步均值4.173秒，datawait2.343秒；修复后358..421共64步均值1.973秒，datawait0.119秒，最长3.367秒，约32.44样本/秒、2.115倍吞吐。rank1/3/0/2分别在377/386/396/399步跨片。排除首步357的82.629秒恢复/首片加载，不当作零启动开销或全程完工保证。CPU可用约397GiB，GPU训练约41906MiB/卡；8033/8034及两活动评估保留。 |

已有v030固定验证集和全checkpoint闭环比较仍未完成，本次性能修复不宣称baseline能力验收通过。

## Latest — plan v030 / train004 constant-LR control (2026-11-30 11:24 CST)

> 当前动作：训练04已由工作台自动从排队转为四A100正式训练；最近API核对66/6000步、worker_alive=true。此前历史记录的“禁止train004”已被本次用户明确方案取代。
> Agent Session：Codex / root continuation；控制与归档4090，训练/推理A100，闭环4090。
> 代码版本：v030绑定提交fe751f5；实际训练使用冻结快照16de64c92dd813816f033a1654b5200c4b8d85e2f6091a3fcb4b42b80fa0cdab。后续本机归档修改不替换该快照，不重启8765。
> 配置：workflow/train004-training.json；完整实跑核对：workflow/train004-submission-receipt.json；本机outputs/workbench_agent_bindings/已验证v030/constant-training、submitted及真实job ID。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 固定学习率兼容与观测核对 | 已完成 | 与实际训练02 finetune配置完全一致，training仅cosine→constant_with_warmup；相同通用N1.7底座SHA6f381d7c...、数据SHA2c8239dd...。原生环境验证0..6000完整LR曲线及多个optimizer/scheduler恢复点：300步warmup，随后固定1e-5。原生Trainer/TrainingArguments支持该配置；72个相关CPU回归通过、7个依赖环境跳过；原生环境额外4项通过。统计为detach观察，不新增forward/RNG，不改变训练目标或流。 |
| 保留已有训练与评估 | 已完成保留；闭环仍运行 | train001/002已完成6000；train003队列failed、step2000完整checkpoint保留，不自动恢复或清理。保留8033/8034共享服务与活动评估56ac5af61a60/9f7a14a5b521；未启动8046或其他新推理端口，未抢占既有进程。 |
| 训练04严格恢复预检 | 已完成 · 100/100；张量已清理 | job b1k2026__v0__v00__train004__preflight001，经同一HTTP preview/start及队列自动50→100严格恢复。四rank optimizer_max_step50、scheduler_epoch50，各rank samples/offset800，保留11个完整状态文件hash；恢复后真实更新至100。完整checkpointSHA6f1f3912451d740349f85c80874459f5856c2d94ed1bc2a8d212d2d08475af97。正式首次更新后工作台于11:23:08经受保护预览/确认永久删除唯一preflight001目录，已核实不存在，不可恢复；保留验收凭证与160416-byte证据ZIP、清理回执，正式checkpoint未动。验收凭证SHA02542a33ba66542eaffa61bcb17e41b7e0dab447472d5ec93bb8b0861dcf666c。 |
| 训练04固定学习率6000步 | 实跑 · 66/6000 | job b1k2026__v0__v00__train004，队列监督PID684463、worker launcher713709、rank0PID713761；输出/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004。四rank同一作业，4×4×4=64；从通用底座独立初始化、optimizer/scheduler重置，正式第50步累计3200样本，lr_used1.6333333333333335e-6、nextLR1.6666666666666667e-6。各主要可训练模块都有非零变化，峰值42350410752bytes/卡（约39.44GiB）；原生分组Loss/梯度/游标/速度持续落盘。正式配方SHA0536ebe012967159ea1fc5fe3621434407963cd23565323fdc601598b094d551。完整保存2000/4000/6000；运行尚未达到300步plateau，不能把原生CPU调度器检查冒充GPU已过300。 |
| 统一固定验证集离线验证 | 未执行 · 执行入口待补 | 用户明确授权固定离线验证，覆盖Skill默认限制；现有工作台无已接入的N1.7固定离线验证执行入口。没有绕过工作台私启脚本、没有虚构验证集样本/noise/time或动作误差。后续需在共享作业生命周期接入适配，再对全部实际保存点执行；训练流保持不变。 |
| 保存点同协议闭环比较 | 部分完成；2条活动评估 | train001 step2000/4000与train002 step2000各10有效回合，均0/10完整成功、Q0。train001 step6000活动job56ac5af61a60，原预算10；train002 step4000原只有2回合，本轮复用job9f7a14a5b521/8034端口追加8，runnerPID433408，seed_cursor2→10，目标累计10，旧结果保留。配置workflow/train002-step4000-topup.json。train002 step6000、train003 step2000和未来train004保存点仍待闭环；6000配置仅准备/推理预览，不是已提交。4090 GPU0已有双环境，不能再塞一组双环境导致显存不足；native wait_for_gpu字段未证实有排队执行语义，未将其当有效队列使用。 |
| 完整参数曲线与比较归档 | 自动归档已接通；最终实验验收待完成 | 接现有5分钟memory-vla-training-archive.timer，不新增HTTP/私有管理器。01/02/03正式终态参数、Loss日志、checkpoint小型元数据、冻结源码及已完成原生闭环已归档；N1.7 collector不复制模型/optimizer或视频。新04每1000步均值/CSV/SVG将随终态收集。历史Trainer日志区间Loss单列，缺失分组/物理误差不补造。原生归档17项测试通过，整库已归档载荷1301文件与49份旧评估校验通过；原生评估清单另逐项校验，活动追加不当终态。报告reports/training/runs/a100/<run>/baseline/training_report.md。 |

工作台持久队列负责每5秒监督04进度/依赖与受保护清理，不需要Agent会话保持。现有归档定时器下次约11:27 CST检查终态/评估，之后每5分钟继续；它只归档，不派发尚缺离线验证或未来闭环。后续人员不重复提交train004、不自动续03、不把训练loss下降或服务ready当Baseline验收通过；当前结论仍为部分完成，不能归因cosine或宣称能力恢复。

## Earlier records

2026-11-29: User specified `Output/B1k2026/v0/v00/train001/step002000/eval001`. Implemented shared path helpers in `benchmarks/b1k2026/artifact_paths.py`; training/checkpoint publication, strict run discovery, evaluation output allocation, result restoration/artifact URLs, Agent plan lookup, and A100 source manifest now use the benchmark-owned path while retaining read-only legacy discovery. New metadata carries `artifact_path` plus existing full `run_id`, `test_id`, and `experiment_id`.

Local verification: 94 passed, 7 skipped across B1K-2026 path, training chain, workbench route, capability, launch, viewer and inference tests; Python compile checks and `plan-v008`/Agent catalog validation pass. No training/evaluation was launched.

8765 `/api/training/sync` completed to `/nvme3/projects/memory_vla/deployments/b1k2026_live`, final digest `c2da07832ab6b8f2236f89fb124b28a8b4a736339815c8b3d4627f9533da882b`, 67 files (including cleanup plan v009). GET confirms `v0_0__test04__exp01__run002` remains formally classified and paused at step1858, worker exited; no B1K-2026 evaluation jobs are active. The old preflight fingerprint no longer matches the new checkpoint publication path, so formal launch is disabled until a bounded engineering preflight revalidates it.

The shared import initially made the remote A6000 evaluation-options GET fail because that host had no `benchmarks` package. Moved the import inside the B1K-2026-only branch; local regression passed, and restarted the existing `memory-vla-web-8765.service` only after verifying no active launch, training, inference or Benchmark jobs. `KillMode=process` was confirmed; service is active under PID 3499772 and the A6000 options route now responds without import error. A100 source sync was rerun after the restart and matches the current local manifest.

No historical files, jobs, records, checkpoints or evaluations have been deleted or moved. `outputs/workbench_agent_bindings/v0_0__test04__exp01__run003.json` remains `submission_pending` with its original v007/test04/exp01/run003 identity; it was not edited or resubmitted. The paused formal `run002` cannot be treated as a disposable test, and the current protected B1K-2026 delete method expressly rejects formal runs. Historical training/evaluation directories were not physically present in the local checkout during read-only inventory; the remote run002 remains present. No directory was created under the new root except the task/plan/progress documentation in this pass.

Current code-ownership audit is documented in `docs/workbench/agent.md`. Shared entry points remain mixed with benchmark-specific behavior; actual relocation is a separate source-organization task and was not performed here.

User also authorized deletion of prior training/evaluation products considered test-stage. Added `workflow/plan-v009.json` for exact protected cleanup. No deletion has occurred: local physical weight/video/job files are absent, no B1K-2026 evaluation jobs exist, but A100 formal `run002` remains paused and the manager rejects formal-run deletion. Do not reinterpret or erase its formal classification without reconciling it through the supported protected route. Historical `run_id`/`test_id`/`experiment_id` values remain untouched; new output metadata records `artifact_path` alongside them.

2026-11-29: User expanded authorization to delete every old B1K-2026 artifact, including formal `run002`, and requested new names without `testNN`/`expNN`. Added a narrowly scoped Workbench permanent-reset option that still requires exact preview digest, explicit authorization, a terminal exited worker, no process holding the target and evidence archival. Local cleanup tests passed (18 tests), source synced to the A100 B1K-2026 deployment at digest `2ac55af140559cac50ada89963570888ccd3a1d1d742a16bb9d3b9bfb20e0fd5b` (68 files).

Protected preview listed only `/nvme3/projects/memory_vla/training/b1k2026/v0_0__test04__exp01__run002`, permanent deletion confirmed at 2026-11-29 12:05 Asia/Shanghai. Workbench now returns zero B1K-2026 training jobs and zero evaluation jobs. The evidence ZIP and cleanup receipt are retained at the deployment archive path recorded in `workflow/identity-reset.json`; the old run is marked discarded. `run003` has no matching job and remains an immutable `submission_pending` audit receipt, explicitly superseded in the migration map. No model/data/runtime/code or other Benchmark output was deleted.

New path/name policy is documented: `Output/B1k2026/v0/v00/trainNNN/stepNNNNNN/{checkpoint,evalNNN}`, official evaluations at `official/step000000/evalNNN`, new ID format `b1k2026__v0__v00__trainNNN`. A small identity helper and official step-zero path change are in place. Full training preview/start integration for the new identity and physical relocation of B1K-only code into `benchmarks/b1k2026/` are not complete; no new training/evaluation has been started. Current source locations and the intended split are summarized in `docs/workbench/agent.md`.

Follow-up after the above status: the run003 `submission_pending` binding was changed to a discarded tombstone; its old ID/test/exp values remain under `legacy_identity`, and `workflow/identity-reset.json` records the mapping. Focused tests now pass 23/23 and the Skill quick validator passes. In Git, test artifacts under `training/b1k2026` and `evaluation/b1k2026` are no longer staged; eight already-tracked obsolete files under `evaluation/V_1_2/official` are staged for deletion. No commit was made.
## Plan v013 — two-A100 formal Task40 baseline first

User authorized a two-A100, 6000-optimizer-step Task40 V0_0 baseline before the repository-wide architecture relocation. Current 8765 status: A100 GPU0/1 are assigned to the preflight, GPU3 has an unrelated active job using about 19 GiB and remains untouched. Task40 manifest is ready with 180 train and 20 validation episodes. The minimum identity/two-rank route is wired and the Workbench preview passed. Engineering job `b1k2026__v0__v00__train001__preflight001` is running on A100 GPU0/1. At step33 a ~52s data-shard stall was observed; surrounding steps were ~1.3s. Plan v013 adds a hard gate: median <=6s and steps >20s <=5%, no OOM/NCCL errors. After step50 strict pause/resume and step100 completion, assess the gate; only then protected-delete the temporary preflight retaining its verified receipt, preview formal `train001` at batch64 (`2×8×4`), and run 6000 steps with full checkpoints every2000. Broad repository relocation remains deferred until final checkpoint verification.

2026-11-29 continuation: Two-A100 preflight `b1k2026__v0__v00__train001__preflight001` completed and passed the v013 throughput gate (100 optimizer steps; strict pause/resume and both-rank updates verified). Workbench protected permanent cleanup removed only its dedicated temporary output and retained acceptance receipt `Output/B1k2026/v0/v00/preflight_evidence/b1k2026__v0__v00__train001__preflight001.json` (SHA-256 `e8380809784e0ab6ac7561934ba7046303fb9214056f136c89c826907e6af1cd`).

An archived-receipt lookup/fingerprint compatibility issue blocked formal preview after cleanup. Fixed it so the archived receipt path is discovered and accepted only when the training-execution source files still match; recipe, data manifest and upstream revision remain fingerprinted. Regression suite: 34 passed. Synced B1K-2026 source to A100 digest `100177e7d325e8af9fb17c89b05f6c4db1d964e9b1d528246be32d20e8addc7c`; formal options now report the 100-step archived preflight as accepted.

Formal Task40 training was submitted through 8765 as `b1k2026__v0__v00__train001`, Workbench job PID 3695714, category `formal_training`, number 1, notes `V0_0 / N1.7：Task40首个两A100正式基线，Batch64，6000步`. Configuration is A100 GPU0/1, 180/20 Task40, 2×8×4=64 effective batch, torchcodec used-frame decode, BF16, fused AdamW, cosine schedule, 6000 optimizer steps and full-state saves every 2000. Initial detail confirms worker alive, output root `Output/B1k2026/v0/v00/train001`, both GPUs allocated and dataset initialization reached the 6000-step loop; it is still at step 0 during model/data startup. GPU3's unrelated job remains untouched. No evaluation has been started.

Follow-up status at the previous inspection: job was `running` at step698, worker alive, with recent optimizer steps around1.3s. Over the first 539 steps, about30 exceeded20s, concentrated in 40–55s waits in `next(dataloader)`. The upstream `ShardedMixtureDataset` prepares one shard at a time on a background thread; each shard preprocesses up to1024 timesteps including video decode and per-step processor work. A100 GPU0/1 showed 70–89% utilization, per-rank CPU near one core saturated, and NVMe3 was not saturated. This explains periodic shard-boundary stalls; changing loader worker/shard settings mid-run would affect cursor/sampling/resume behavior, so the active recipe remains unchanged. Continue monitoring the active job to step6000 and verify its full-state checkpoints, hashes and report before any code relocation.

2026-11-29 user clarification: The project refactor is whole-repository scope, not just moving B1K-2026 modules. The previous V2.1 isolation wording is obsolete; do not inspect V2.1. New plan v014 covers active training, checkpoint verification, whole-project ownership audit, shared Workbench/Benchmark adapter architecture, project-wide code relocation, and task-aware artifacts. Target per-run layout: `trainNNN/run.json`, `trainNNN/data_manifest.json`, `stepNNNNNN/checkpoint/checkpoint_manifest.json`, and `stepNNNNNN/eval/taskNNN/evalNNN/evaluation.json`. No broad code relocation has started while training is active.

2026-11-29 user authorized beginning whole-project migration while training continues. Plan v015 makes migration and checkpoint verification parallel branches and requires no Workbench restart/source mutation of the running snapshot. Added `docs/architecture/project-structure.md` with current ownership inventory, destination architecture, and task-aware artifact contract. B1K-2026 training adapter/remote adapter/config/acceptance/worker, strict resume, data audit/split-manifest/preparer and capability adapter now live under `benchmarks/b1k2026/{training,data}/` and benchmark root; old `train/v12_*.py`, `scripts/*v12_b1k2026.py`, and `src/v1_2_groot_baseline/b1k2026_*.py` paths are compatibility shims. `pyproject.toml` now includes the Benchmark package in wheel discovery. Independent review found remote RPC and standalone CLI compatibility regressions; snapshot-aware legacy import fallback and root-path bootstrapping are added. Focused suite: 56 passed, 10 skipped; both CLI wrappers work with `PYTHONPATH` unset from `/tmp`; wheel builds and contains the relocated package; `git diff --check` and Python compile checks pass. No Workbench restart or source sync performed. Active training remains on immutable snapshot `deployments/b1k2026_snapshots/100177e7d325e8af9fb17c89b05f6c4db1d964e9b1d528246be32d20e8addc7c`; latest query showed `running` at step1156/6000.

2026-11-29 continuation: plan v016 continues the full migration while preserving train001. Read-only 8765 GET confirms the original formal Task40 job remains running on A100 GPU0/1, PID 3695809, at step1358/6000; its frozen snapshot and outputs were not touched. Relocated the B1K-2026 policy lifecycle and runner/evaluator/server adapters into `benchmarks/b1k2026/{inference,evaluation}/`; old `evaluation/scripts/` paths now alias the package implementation for import and CLI compatibility. Added task-scoped allocator paths `stepNNNNNN/eval/taskNNN/evalNNN` (official weights use step000000), and wired new training start/checkpoint/evaluation producers to write `run.json`, `data_manifest.json`, `checkpoint_manifest.json`, and `evaluation.json`. Historical output readers retain their old glob/path fallbacks. Updated architecture, workbench and Skill directory rules. Regression after these changes: 50 passed, 7 skipped; CLI wrappers work from `/tmp` with `PYTHONPATH` unset; wheel contains relocated adapters; compileall and `git diff --check` passed. These source changes are local only; 8765 was not restarted and no source sync was done. Remaining migration includes the B1K-2026 simulation adapter, other Benchmark ownership slices, shared Workbench boundary cleanup, independent review and wider regression. No migration completion claim yet.

Independent review found that the initial evaluation record mislabeled training-data hash as evaluation-data identity and did not bind the actual simulator seed; it also found legacy checkpoints could emit new results in legacy paths. Corrected the schema to separate `training_data_manifest_sha256` from an evaluation-data manifest (pinned BEHAVIOR commit, asset versions, task/instance and digest), set evaluator seed explicitly to the upstream BEHAVIOR default `0`, pass it into `DEFAULT_EVAL_SEED`, validate the NumPy-compatible uint32 range, and reject new evaluation from legacy checkpoints. Added regression assertions; 53 focused B1K tests passed, 7 skipped. Independent review rechecked the fixes and only requested the uint32 upper bound; that is now enforced at both Workbench and contract boundaries.

Continued ownership migration: moved LIBERO data, training, evaluation and Workbench adapters from `src/v1_groot_memoryvla/benchmarks/libero` and `evaluation/scripts/libero_dashboard.py` to `benchmarks/libero/{data,training,evaluation,workbench.py}`; kept old module paths as import/CLI shims and updated the shared BenchmarkManager to consume the package adapter. CLI help works through old module paths. V1 environment LIBERO tests: 5 passed; shared benchmark tests: 30 passed, 2 excluded because the checkout lacks the unrelated legacy protocol artifact; B1K migration suite: 127 passed, 7 skipped. No benchmark job or simulation was launched. Migration remains incomplete; shared server/UI and other adapters still need ownership work and review.

Latest read-only training poll: train001 is still running on A100 GPU0/1, PID3695809, step1747/6000. Package validation after LIBERO migration: `pip wheel` contains both B1K-2026 and LIBERO adapters; `compileall`, staged/unstaged diff checks pass; old LIBERO CLI wrappers run `--help`. LIBERO Workbench tests specifically: 4 passed. The 8765 service remains untouched.

The independent review caught one more real LIBERO migration break: the Workbench adapter built module names at the old package depth. Replaced concatenation with explicit module mapping to `benchmarks.libero.data.prepare`, `.training.train`, and `.evaluation.evaluate`; all three canonical CLI `--help` invocations now resolve, and the four LIBERO Workbench planning tests pass. This was a source-path issue only; no training/evaluation job was launched.

After that correction: B1K migration/API suite 127 passed, 7 skipped; shared benchmark suite 30 passed, 2 deselected because the checkout lacks its unrelated legacy evaluation protocol JSON; V1 LIBERO suite 5 passed. Python compile and both staged/unstaged diff checks pass. Latest 8765 GET: train001 remains running on A100 GPU0/1, PID3695809, step1797/6000. No service restart, remote source sync, training control, or output mutation was performed.

Independent review found the moved LIBERO evaluation subprocess inherited `PYTHONPATH` without the repository root, so its old import shim could not resolve the new package. `scripts/libero_rollout.py` now inserts the repository root and imports `benchmarks.libero.protocol` directly. Reproduced the previous `/tmp` launch environment: `libero_rollout.py --help` now passes; LIBERO planning tests 4/4 and V1 LIBERO suite 5/5 pass. Latest training GET remains running at step1841/6000 on GPU0/1. No job/service was modified.

2026-11-29 migration continuation: moved generic checkpoint-note persistence to `workbench/artifacts/checkpoint_notes.py` and generic benchmark-scoped human annotation storage to `workbench/artifacts/annotations.py`. Kept `evaluation/scripts/checkpoint_notes.py` and `workbench_annotations.py` as compatibility shims; benchmark episode-key resolution remains outside the generic storage layer. Added `workbench` package discovery to `pyproject.toml`, updated architecture/workbench ownership docs, and bootstrapped the repository root from the legacy shims so callers with only `PYTHONPATH=evaluation/scripts` continue to work. Independent review found that isolated-import regression; the fix is covered by a subprocess test launched from `/tmp`. Focused viewer/artifact regression: 29 passed; compile and staged/unstaged diff checks passed. The adjacent `benchmark_dashboard` test selection exposed two unrelated V2 historical tests requiring the absent ignored file `Output/test_02/experiment_01/evidence/evaluation_protocol-v003.json`; reproduced and confirmed the missing-file cause, left those artifacts/code untouched. No training, evaluation, Workbench service, source sync or output was modified.

Continued the shared Workbench move: canonical HTTP/API server implementation now resides in `workbench/api/server.py`; `evaluation/scripts/view_results.py` preserves the CLI/import path by executing the same file in its own module namespace, preserving test and legacy Handler configuration behavior. All server references to sibling assets now resolve explicitly to existing `evaluation/scripts` resources, and the normal source sync manifest includes `workbench/` and `benchmarks/`. No UI page was added or redesigned. Shared server/device/resource/2026 route suite passed (106 tests); wheel and import checks continue below. Latest read-only A100 Workbench GET: original train001 running on GPUs 0/1, PID 3695809, step 2373/6000; no control or source sync performed.

Also relocated the shared experiment workflow/catalog reader to `workbench/experiments/catalog.py`, retaining the `evaluation/scripts/agent_experiments.py` import shim. Focused server/artifact/resource/route suite passed 135 tests; the B1K migration/API selection passed 72 tests with 10 skips; V1 LIBERO contract passed 5 tests in its configured environment. Legacy server and catalog entry points work from `/tmp` with only the historical `evaluation/scripts` path. `view_results.py --help`, package build checks, Python compile, and staged/unstaged diff checks pass. Shared UI files remain in their pre-existing frontend/resource directories; SSH self-executing registry/download/transfer scripts remain in place pending a package boundary that preserves their remote single-source execution. Latest read-only training GET: the original worker is still running at step2613/6000 on GPU0/1, PID3695809. No training/evaluation, UI redesign, service restart, remote sync or artifact mutation occurred.

2026-11-29 migration continuation (plan v018): moved the existing UI assets into `workbench/ui/` without content/design changes; legacy URLs are relative symlinks. Moved shared storage/download/transfer/device modules into `workbench/resources/` and `workbench/devices/`, retaining self-contained remote RPC source behavior and old-path exec shims. Moved shared training/Benchmark job controllers and worker into `workbench/jobs/`; legacy paths execute the same canonical source. The standalone A100 training RPC is canonical at `workbench/jobs/training_remote.py`, with its old source path kept as a symlink. Moved N1.7/B1K-2026 contracts under the benchmark package with an old-module alias preserving monkeypatch/import compatibility. Extracted B1K-2026 evaluation launch preparation/artifact helpers into `benchmarks/b1k2026/evaluation/workbench.py`. Fixed canonical evaluation runner root bootstrap.

Added task-scoped artifact HTTP path validation and protected-cleanup discovery for `eval/taskNNN/evalNNN`, retaining old flat-layout reads. Parameterized the HTTP artifact regression across both layouts. Updated architecture/frontend/workbench docs, Skill's stale V2.1-isolation wording, and CPU CI sparse-checkout/compile paths. Local checks: 256 passed, 7 skipped, 2 deselected (missing ignored historical V2 evidence); Workbench adapter Node 12/12 and download UI passed; Python compileall, wheel build (including canonical packages/UI), and `git diff --check` passed. Browser test could not run because no registered Playwright environment is present; no dependency/environment was installed. Updated a stale DOM harness to model the current shared adapter and overview behavior; no frontend behavior was changed.

Read-only GET at validation time confirms the unchanged formal Task40 run `b1k2026__v0__v00__train001` remains running at 3307/6000, PID 3695809, A100 GPU0/1. No service restart, source sync, training control, evaluation, or artifact mutation. Therefore runtime deployment and final checkpoint/report/closed-loop acceptance remain pending the natural end of the active run. Local source migration committed on `main` as `b19ac34` and validation status as `a793045`; both are pushed to GitHub `origin/main`.

2026-11-29 migration continuation (plan v018): moved the existing UI assets into `workbench/ui/` without content/design changes; legacy URLs are relative symlinks. Moved shared storage/download/transfer/device modules into `workbench/resources/` and `workbench/devices/`, retaining self-contained remote RPC source behavior and old-path exec shims. Moved shared training/Benchmark job controllers and worker into `workbench/jobs/`; legacy paths execute the same canonical source. Moved N1.7/B1K-2026 contracts under the benchmark package with an old-module alias preserving monkeypatch/import compatibility. Fixed canonical evaluation runner root bootstrap.

Added task-scoped artifact HTTP path validation and protected-cleanup discovery for `eval/taskNNN/evalNNN`, retaining old flat-layout reads. Parameterized the HTTP artifact regression across both layouts. Updated architecture/frontend/workbench docs, Skill's stale V2.1-isolation wording, and CPU CI sparse-checkout/compile paths. Local checks: 60 passed, 7 skipped, 2 deselected (missing ignored historical V2 evidence); Workbench Node adapter 12/12 and download UI passed; Python compileall, wheel build (including canonical packages/UI), and `git diff --check` passed. Browser test could not run because no registered Playwright environment is present; no dependency/environment was installed.

Read-only GET confirms the unchanged formal Task40 run `b1k2026__v0__v00__train001` remains running at 3125/6000, PID 3695809, A100 GPU0/1. No service restart, source sync, training control, evaluation, or artifact mutation. Therefore runtime deployment and final checkpoint/report/closed-loop acceptance remain pending the natural end of the active run; local migration changes are not yet committed/published.
# Plan v019 — A100 native inference and one-4090/two-environment Task40

> Current action (2026-11-29): Task40 evaluation `1739041d29fb` is initializing two independent native simulation processes on 4090 GPU0; both reached OmniGibson scene loading. No completed episode or score yet. Keep the original completed training and unrelated jobs unchanged.

| Stage | Status | Evidence |
| --- | --- | --- |
| 恢复工作台连接 | Complete | Restored 127.0.0.1:8765; external `https://server-4090.tailf0df2c.ts.net:8443/workbench` returns HTTP200. Added persistent user service definition; active HTTP PID3898614 uses KillMode=process. |
| 核对最新训练与规范权重 | Complete | A100 formal `b1k2026__v0__v00__train001` completed 6000/6000. Actual checkpoint path `Output/B1k2026/v0/v00/train001/step006000/checkpoint`; SHA256 `a74cb3304218b5cffaeadb59190c999df901b47ed22db24bf9e335af10b20a7b`. Workbench transfer `0d26976cfed78cbbd819` completed 23/23 files, 25,548,102,972 verified bytes; local copy registered as weights. Original canonical path was preserved. Frozen training worker predates checkpoint_manifest/run.json publication; actual b1k2026_training.json and all full-state hashes are verified, not fabricated. |
| 接通A100原生推理 | Complete | A100 GPU0 PID3381003 endpoint172.28.62.17:8033, GPU1 PID3387669 endpoint172.28.62.17:8034, both ready. Each binds the same exact Step6000 checkpoint, Task40 task_description, upstream ace36d935b376fbf25cd56371e23877b95407c40, independent temporal state. Shared frontend now exposes A100 and local N1.7 adapters. |
| 单4090双环境Task40评估 | Running | Preview/start job `1739041d29fb`, parent PID3906749, physical GPU0 UUID GPU-49fbbb98-a702-2adb-f148-a55b95f77252. Instance index0 / actual301 / seed0 / port8033, index1 / actual302 / seed1 / port8034; one episode per environment, total2. Canonical output `train001/step006000/eval/task040/eval003/env01` and `env02`. Both real native processes have passed the Kit import/JIT check and reached scene loading. |
| 核对实际运行与归档证据 | Running | 39 focused CPU tests passed; live 390px browser confirms visible/enabled A100 and no horizontal overflow or page errors. Continue checking scene initialization and policy decisions before claiming closed-loop runtime success. |

Failed startup evidence is retained: `464b714ff9c1` / eval001 failed because Isaac's bundled coverage lacks Numba's expected Tracer API. `a3983877213f` / eval002 passed that import but failed because early OmniGibson seed import loaded the incompatible CFFI backend before CFFI isolation. The evaluator now preloads the matched Isaac CFFI pair first, disables only Numba's optional code-coverage integration during import, and restores coverage module state. Full actual-environment import/JIT probe passed before eval003. These failures have zero valid episodes and must not enter a success-rate denominator. No scientific configuration or checkpoint changed.

# Plan v020 — reuse the shared training, inference and evaluation interface

> 当前动作：共用界面已完成并在8765确认生效；Task40原有评估已结束。
> 完成量：4/4计划节点完成；Task40有效回合2/2完成，成功0/2。
> Agent Session：Codex / root continuation；机器：4090，既有推理在A100。
> 代码版本：计划提交97f6344及本次共用前端实现；配置与权重保持train001 / step006000不变。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 核对界面复用边界 | 已完成 | 训练、推理服务与结果组件原已共用；剩余分叉为独立launch-n17评估表单。 |
| 复用推理评估交互 | 已完成 | 删除独立表单；2026使用2025的launch-new公共控件及检查/提交流程。workbench_adapters.js声明能力并转换原生请求；保留精确checkpoint/hash、任务、seed、备注、录像和双环境独立策略身份。修复展开推理面板切换Benchmark后未重新读取权重的问题。 |
| 验收共用交互与数据隔离 | 已完成 | Node适配测试15/15；聚焦Python界面测试3/3；真实Chromium在1440/1024/768/390/320宽度全部通过，覆盖公共表单、双环境请求、预检失效、2025多轮/双卡/阶段恢复以及两边草稿恢复。实时8765的390px页面无脚本错误或横向溢出，A100可用且无独立2026表单。Python旧界面全套27通过12失败；读取修改前HTML对照也是同样12项失败（26通过，排除已更新的原生表单测试），没有新增失败。未重启HTTP或重新启动实验。 |
| 核对既有双环境评估 | 已完成 | 工作台1739041d29fb为complete，returncode=0。实例301/seed0与302/seed1均4857步结束，success=false、Q=0，成功0/2；不能据此声称模型成功。eval003/env01与env02各有原生JSON和MP4，失败启动eval001/002仍保留且不计成绩分母。 |

2026后端当前每环境一回合，界面据实际能力锁定；2025的多轮与阶段恢复仍保留，复用UI不表示2026已支持这些后端能力。证据与结果位于`train001/step006000/eval/task040/eval003/`；未改变训练、权重、任务协议或运行源码快照。

收尾核对：工作台无运行中或排队评估依赖后，经受保护的`/api/inference/stop`关闭本批A100 PID3381003/port8033与PID3387669/port8034；工作台均回报stopped。`/api/services`确认两进程已消失，GPU0/1显存分别35/32 MiB。评估JSON、两路录像和训练权重保留，无重跑或资源删除。

# Plan v021 — shared native evaluation controls (2026-11-29)

| Stage | Status | Evidence |
| --- | --- | --- |
| 核对评估管理与录像协议 | 已完成 | Confirmed original native evaluator control loop runs at 30Hz; video sampling wraps only `_write_video`, while observations/actions/simulation steps remain unchanged. Existing eval003 was dual-environment, 2 completed episodes total, job `1739041d29fb`; no request object existed in its archived plan. |
| 接通共用评估操作 | 已完成 | 2026 shared form now supports arbitrary round budgets, append via the original evaluation record into a new `envNN` folder with continued seed cursor, preview/confirmed per-evaluation deletion, pause routing, and 2/16/32/64x recording sampling. Capability metadata distinguishes independent-round append from unverified same-rollout stage restoration. |
| 验收接口和共用页面 | 已完成 | CPU/native fixtures: 12 tests; combined backend regression: 76 passed. Adapter: 16/16. Chromium shared UI checks passed at 1440/1024/768/390/320 widths including append, preview invalidation and delete confirmation. Native paused/failed records rediscovered after HTTP restart. No real evaluation was appended or deleted, no training/GPU task started. |

Deployed to the existing 8765 HTTP service after checking jobs and KillMode=process. External :8443/workbench returns HTTP200; services local/remote/a6000 remain healthy. Read-only live Chromium at 390px confirmed eval003 append/delete buttons, shared append target/service selector, editable rounds and recording speed with no horizontal overflow or script errors. Existing eval003 still has exactly two recorded episodes. Screenshots: `/nvme3/tmp/memory_vla/shared-launch-review/live-native-controls-390.png` and `live-native-recording-390.png`.

> Limitation: a true continuation from an intermediate simulator stage within the same episode is still not supported; pausing preserves completed episodes, then the user may continue remaining budget or explicitly append independent episodes. Real-GPU pause and recording output were not exercised in this UI/API repair.

# Plan v022 — usable baseline assessment (2026-11-29 / 2026-11-30)

> 当前动作：step2000/4000两组闭环均已通过工作台启动，共20回合；核对场景和策略执行。
> 完成量：训练/推理审计完成；新增闭环 0/20，尚未验收基线能力。
> Agent Session：Codex / root continuation；机器：4090 发起，A100 推理，4090 仿真。
> 代码版本：计划提交 24ba1f1；A100 部署 digest f70e8570380ed11d11e8bcc6bd6e6fd01c1341caf011ab8f9946f33fb2db3209，上游 ace36d935b376fbf25cd56371e23877b95407c40。
> 配置：workflow/step2000-eval.json、workflow/step4000-eval.json；每权重两环境、每环境5回合、实例索引0/1、seed0..9、temporal ensemble、RTC off、原始任务文本。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 核对训练与推理差异 | 已完成 | 6000步Loss有限并持续下降；验证关闭，没有过拟合曲线。新版2个不同实例/seed均失败；旧45%为Task Progress，旧完整成功0/10。审计与参数表见baseline_assessment_2026-11-29.md。未确立应修改的训练超参。 |
| 配对保存点闭环 | 进行中 · 0/20回合 | 四路A100推理preview通过且均ready。step2000 SHA a99f2ecdb10e433f1aee13dd6262dd7e937d5670659d01be357c12c28f10b542，GPU1服务8041 PID3650837/ticks1430746375与8042 PID3653979/ticks1430755987；闭环作业90aaff8721b3，PID4050419，4090 GPU0双环境，输出train001/step002000/eval/task040/eval001，预算10回合。step4000 SHA 700e02da3c28c1dcda4ff99ed62f2c3f4e27cf78874b2d168529556c8eb05580，A100 GPU2服务8043 PID3659663/ticks1430772260与8044 PID3662412/ticks1430780121；闭环作业f7518606c5f6，PID4054222，4090 GPU1双环境，输出train001/step004000/eval/task040/eval001，预算10回合。两组原生任务文本、实例、种子、控制协议、超时一致；没有改动训练权重或科学配置。 |
| 选择基线与重训决策 | 待开始 | 用户已授权必要重训。目前先比较已有保存点，不重复相同配方/seed。没有已验收的可用Baseline，不把服务ready当作闭环成功。 |

工作台23:54:49重载使前一轮两个只读推理预检连接断开；核对jobs无新增服务后重新预览。未重复提交作业，未改动既有用户服务8033。4090 GPU1另有已运行17天的用户teleop进程PID1493945，约6038MiB显存；保留该进程，当前双环境预算留有余量。

step2000评估start在全局RESOURCE_START_LOCK后等待，HTTP客户端90秒超时；随后只读查到已受理的90aaff8721b3，未重发start。初始runner已生成env01/env02子进程；仍在校验远端权重身份，尚未据此宣称仿真动作已开始。

# Plan v023 — overnight lower-LR control (2026-11-30)

Agent Session: Codex / root continuation; controller4090, training/inferenceA100. Existing train001 is complete6000. At00:20 CST, A100 GPUs0/3 use35/36MiB; GPUs1/2 serve active evaluations. Existing paired evaluations remain running with no finished native metrics yet. Four services8041–8044 are redundant; keep connected episodes intact and share one isolated service per checkpoint next time. Preserve unrelated8034 and teleop processes.

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 并行基线对照 | 进行中 | Existing paired eval jobs90aaff8721b3/f7518606c5f6 retained. Lower LR1e-5 is a controlled hypothesis, not proven cause. |
| 低学习率严格恢复预检 | 待启动 | Workbench currently hardcodes first formal ordinal, stale train001 template and GPU0/1; fix these source restrictions while retaining exact preflight/source/data gate. New identity comes from protected allocation. |
| 低学习率6000步对照训练 | 未启动 | Same generic base, all other scientific parameters retained, GPUs0/3; formal submission requires completed matching strict-resume evidence. |
| 选择基线与闭环验收 | 待开始 | No baseline accepted from loss alone; need actual native results and behavior evidence. |

# Plan v024 — four-rank Batch64 control (2026-11-30)

Before any new training submission, user requested configuration/rationale and explicitly allowed four A100 ranks when only inference is active. Explained same generic-base initialization, Task40 180/20, original freezing/optimizer/precision/scheduler/dropout/seed, peak LR1e-5,4×4×4=64,6000 steps and full saves every2000. Four ranks alter arithmetic and data sharding; no bitwise equivalence claimed. Workbench allocated train002. The previous two-rank preview failed before launch: relocated `benchmarks` package was absent from child manifest-check PYTHONPATH. Reproduced the import failure from `/tmp`; correct package search path, retaining full data verification.

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 低学习率严格恢复预检 | 已提交 · 初始化中 | Workbench preview passed and start accepted `b1k2026__v0__v00__train002__preflight001`, launcherPID3703921, output`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train002/preflight001`. Actual4 rank PIDs3703977/3703978/3703979/3703980 observed. Snapshot digest`d52638e77c2fda661583a33938501b3615629f50f242489e75a66ab3e359aebd`, source commit2334a16 plus preserved dirty-tree hashes in job.json. GPU0–3 UUIDs182f3808/a9b38e95/996ed9bb/1bf501ca. Task40 manifestSHA2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786. No real optimizer step yet at initial check. |
| 低学习率6000步对照训练 | 未启动 | Requires same four-rank recipe/source/data accepted after pause50 and strict resume100. |
| 配对保存点闭环 | 进行中 | Existing20-episode budget preserved; no new evaluation submissions. |

v025 follow-up: user explicitly authorizes continuing and deleting temporary preflight outputs. Preflight reachedstep50, saved full checkpoint and exited (`paused`, worker_alive=false). Every rank0–3 had nonzero parameter deltas bystep12; samples768=12×64. Peak allocated42353433600 bytes (~39.45GiB/rank); ~2.0–2.2s/update during this short window, no OOM. Protected strict-resume preview validatedstep50 and engineering_revision=false; actual resume accepted with launcherPID3719054 and unchanged6000-step scheduler/stop100. Temporary tree measured29GiB before resume; cleanup remains pending until completed acceptance and verified formal launch. Current latest binding for formal launch isv025/low-lr-training; original preflight bindingv024 retained. Tests:41 passed,7 skipped (native dependency-specific tests unavailable to system Python); real four-rank run is being checked separately.

# Plan v025 — strict acceptance, formal launch and temporary cleanup (2026-11-30)

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 低学习率严格恢复预检 | 已完成 · 100/100 | Workbench complete, worker_alive=false. Full checkpointSHA8be334b4d09067a37d56912b0c4f677f3986ed14bec413b1970b53bcc86899d9; complete=true, parameter_update_verified=true, world_size4, rank_update_verified=[0,1,2,3]. Each resume event has optimizer_max_step50, scheduler_epoch50 and800 consumed samples/rank; later updates reached100. Dataset shard decoding caused intermittent ~40s waits; steady compute ~2.1s, so no reliable whole-run ETA from short compute-only windows. |
| 低学习率6000步对照训练 | 实跑 · 47/6000 | Workbench job`b1k2026__v0__v00__train002`, launcherPID3745076, rank0PID3745128; output`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train002`. Source snapshot`1d3c4bb6acd8e845fff7e40af48438a8ba56e4397d9e9e1d7e05ca218dc397b5`, recipeSHAa262f7c2b61ea2521bde0dd7812622fc1c33db286decb4cf102ec4deeff8b01c. Actual4 ranks updated, samples1216=19×64 at initial verification; later observedstep47. Full6000-step budget, complete saves every2000, no preflight stop controls in formal request. Exact configurationworkflow/low-lr-training.json, bindingv025/low-lr-training. |
| 清理预检临时产物 | 已完成 · 永久删除 | Protected Workbench preview/confirm deleted only`train002/preflight001`, allocated63680659456bytes (~59.31GiB), recoverable=false. Actual target absent, preflight job removed from jobs; formaltrain002 remainsrunning. Acceptance76567bytes + evidenceZIP83803bytes + cleanupreceipt2680bytes retained (~159KiB total). ReceiptSHA063aaecf1343fb52112ab6221b1771dd5b64f6c3905ebc2c69a075abe771c927; local summaryworkflow/low-lr-preflight-cleanup.json. A100 diskfree762939940864bytes after cleanup; priorstep2000/4000/6000 checkpoint directories andb1k2026_training.json still present. |
| 配对保存点闭环 | 进行中 · 4/20新回合 | step2000 and4000 each completed instance301/seed0 and302/seed1, both0/2 full success and Q0,4857steps/episode. step6000 earlier same paired cases also0/2. No task-progress field recorded; do not call it0. Remaining native rounds continue; services8041–8044 retained because they have live dependencies. |
| 选择基线与闭环验收 | 待开始 | Formal completion and matched closed-loop evidence still required. |

Sampled completedinstance301 video at1fps of the16× recording (ten montage frames spanning the episode): step2000 views move past/away from the microwave counter; step4000 head view faces upward toward the ceiling in most sampled later frames. No successful bag placement/heating is visible in these samples. This is sparse video evidence, not full-frame event annotation or proof of intent; no automatic human-review label was written. Source videos remain in eachstep/eval/task040/eval001/env01/videos/make_microwave_popcorn_301_0.mp4. New native scores do not establish the learning-rate hypothesis and do not accept a usable baseline.

00:07 CST核对：四路均通过启动时远端权重复核。step2000仿真PID4050958/4051025，step4000仿真PID4055194/4055293，均有实际CPU活动并进入原生SimulationApp/场景加载，未发现启动异常；尚无完成回合，不宣称策略动作或任务成功。两组作业在工作台均为running，预算各10。共用runner负责固定预算回合及产物落盘；本轮未安排按评估结果自动派发重训或后台定时巡检。后续须读取真实结果和视频，再决定训练处方；无运行/排队依赖后，仅经工作台释放本次8041–8044四路服务，用户8033保留。

# Plan v026 — shared training queue and strict-resume repair (2026-11-30)

> 当前动作：源码与隔离验收通过，等待安全发布控制面；不重启活动训练。
> 完成量：206 Python tests passed,7 environment-specific skips;22 adapter tests passed;N1.7 shared-page browser and three-Benchmark/five-width regression passed. Real GPU queue submissions0.
> Agent Session：Codex / root continuation；机器：4090开发/隔离测试，A100既有四卡训练。
> 代码版本：计划73b771b；实现仍在当前共享工作区，包含其他会话的未提交管理/界面改动，未整体暂存。
> 下一步：用户授权仅HTTP控制进程重载，或train002完成后的安全发布窗口；经原sync/API发布并核对原worker，然后做已获批任务的真实队列验收。没有新私人调度器或后台重启任务。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 补齐工作台排队与严格续跑 | 源码/CPU/浏览器通过；线上待发布 | Shared persistent FIFO/device lock,dependency and capacity recheck,canonical identity,waiting cancel/requeue,strict same-run resume including queued resume,and explicit archived rollback of unsaved failed updates. A real CPU supervisor waited on a paused dependency,deduplicated a second process and exited after cancellation;no model spawned. Protected automatic cleanup starts only after the matching formal run has a real update. Test caught and fixed snapshot-only fields accidentally restored into worker status. Archived acceptance now rejects changed training-execution hashes. See docs/workbench/n17-training-lifecycle.md. |
| 低学习率6000步对照训练 | 继续实跑 · 496/6000 | Read-only live API:train002 running,worker_alive=true,rank0PID3745128 unchanged. LR1e-5,Batch64,fourA100,original6000 budget/source retained. No pause,restart or scientific changes this turn. |
| 配对保存点闭环 | 继续运行 · 8/20 | Live jobs90aaff8721b3/f7518606c5f6 each have4 completed native metrics,success0/4,Q=[0,0,0,0]. No new evaluations submitted;original budgets and dependent inference services preserved. Missing historical task progress remains unrecorded. |
| 评估下一轮训练是否必要 | 暂不选择第三档LR | Current1e-5 has no closed-loop result. A3e-5 trial cannot yet distinguish the LR hypothesis from preprocessing/state/action/protocol differences. No evidence justifies changing dropout,freeze scope,scheduler or normalization alongside LR. Prioritize current control completion and matching inference/preprocessing verification. This is a provisional decision,not a usable-baseline claim. |
| 提交有依据的后续训练队列 | 未执行 | No train003 allocation,preview,start or queue receipt. Running8765 retains its imported remote class/manifest;publishing the shared queue needs a safe control-plane reload. Existing architecture forbids restarting8765 during active snapshot training without user override;did not bypass using an old/private entry. |
| 选择基线与闭环验收 | 待验收 | No accepted usable baseline yet;training loss and engineering tests are not closed-loop capability evidence. |

Previous preflight cleanup was performed by Agent via protected Workbench deletion. This patch adds Workbench-owned automatic cleanup for matching completed preflights after verified formal launch;paused/failed/resumable or referenced artifacts remain protected,cleanup failures are persisted,formal checkpoints are untouched. No experimental artifacts were deleted this turn. Temporary CPU/browser fixtures are automatically disposed by their test harnesses.

# Plan v027 — backend published and train003 durably queued (2026-11-30)

> 当前动作：用户要求的唯一正式 train003 已入队；无需当前 Agent 会话存活，工作台监督进程自行等待依赖。
> 完成量：后端发布、真实预检排队及正式训练排队均已核实；新正式训练0/6000，预检0/100，尚未执行GPU验收或验收Baseline能力。
> Agent Session：Codex / root continuation；控制端4090，队列与后续训练A100。
> 代码版本：计划提交2046560；当前共享工作区真实哈希同步为0feb65bba3c8fe20dab56adbf19ab29bb1c3b25681803c947868fc6a7be86a2d（108files）。保留其他会话未提交改动，不将dirty-tree部署伪称为纯提交版本。

| 阶段 | 状态 | 证据 |
| --- | --- | --- |
| 上线共用队列与续跑后端 | 已上线 | 仅重载8765 HTTP，KillMode=process，最终HTTP PID4165105。通过原/api/training/sync发布独立live树；options声明enqueue/resume/cancel/auto_resume_preflight/cleanup_preflight/strict_budget。233 Python tests passed,7 environment-specific skips；共用N1.7浏览器验收通过，所有写请求拦截。 |
| 低学习率6000步对照训练 | 保留实跑 · 1014/6000 | train002 rank0PID3745128未变，worker_alive=true；原冻结快照1d3c4bb6acd8e845fff7e40af48438a8ba56e4397d9e9e1d7e05ca218dc397b5完全保留，没有暂停或重启训练。 |
| 配对保存点闭环 | 保留运行 · 12/20 | 原作业90aaff8721b3/f7518606c5f6与PID4050419/4054222未变，各已有6回合原生结果；本轮未新增评估预算或推理服务。HTTP重载后发现活动作业仅在内存、终态发现逻辑不恢复starting记录；以确切runner argv/output和PID启动token恢复可见性，不重启rollout。 |
| 排队训练03严格恢复预检 | 已排队 · 0/100 | 原工作台preview/start受理b1k2026__v0__v00__train003__preflight001；首次调度因历史terminal queues/name_migration缺config.json失败，GPU worker尚未启动。先复现测试，再过滤不参与调度的终态记录；经同一preview/resume携确切新哈希与reason恢复原身份，保留错误与queue_recovery_events。监督PID3877047存活，waiting_for_runs=[train002]，worker_alive=false。计划50步完整暂停、同run严格恢复至100，scheduler horizon仍6000。 |
| 排队训练03中间学习率对照 | 已排队 · 0/6000 | 唯一新正式job b1k2026__v0__v00__train003，监督PID3878696存活，队列等待train002和train003__preflight001。四A100 GPUs0/1/2/3，4×4×4=Batch64，独立通用N1.7底座重置，仅峰值LR3e-5；Task40 180/20、冻结范围、seed42、cosine5%warmup、WD1e-5、dropout0.2、完整保存2000均保留。源码与预检同一冻结快照0feb65...；正式配方SHA8cc78ad93d7cfecc3d880fe66ec31ee6422436ee17788b096f03286cebe59a9d。配置workflow/train003-training.json；绑定v027/queued-control已在outputs/workbench_agent_bindings核实。 |
| 基线闭环后续验收 | 待执行 | 3e-5是有界单变量探索，不是已证明的LR故障诊断；排队成功不等于训练完成或能力合格。不改动其他科学参数，不承诺九点前完成。 |

正式任务显式cleanup_preflight=true，工作台将在其首次真实参数更新后归档小型验收凭证，并经原受保护preview/confirm永久删除已完成且无活跃引用的专属预检张量；不删除正式checkpoint。本次没有新的预检张量产生或被删除。队列每5秒核对依赖、FIFO和容量，不抢占现有作业；预检失败时正式任务不启动，人工暂停不会自动撤销。

完整提交与核对回执：workflow/train003-queue-receipt.json；预检配方：workflow/train003-preflight.json。下次检查以原工作台队列依赖变化为触发；后续人员先读本计划和真实jobs，不重复提交train003、不新建train004。

# Plan v028 — scheduled recent-checkpoint evaluation (2026-11-30)

> 当前动作：已补交唯一缺失的train002/step2000闭环，双环境worker正在初始化。
> 完成量：评估1条已提交、工作台running；原生完成0/10回合；train001已评估保存点跳过，train003尚无checkpoint。
> Agent Session：Codex scheduled checkpoint evaluation；控制端4090，推理A100，仿真4090。
> 代码版本：计划提交f24e2ef；保留共享工作区已有未提交修改，未修改运行中训练快照。
> 配置：workflow/train002-step2000-policy.json、workflow/train002-step2000-eval.json。

| 阶段 | 状态 | 证据 |
| --- | --- | --- |
| 核对最近保存点及已有评估 | 已完成 | 实时jobs：train002 running约3476/6000；唯一已完成权重step2000，SHA256 bd2065b998bab50cc31a9da56b8bfd58b120f45ac584eb9dc98439cf01bb6f49；无匹配评估。train003及其预检均queued/0步。train001的step2000/4000/6000闭环均complete，未重复提交。 |
| 补跑最近保存点闭环 | 已提交 · 初始化中 · 0/10 | 原工作台同配置preview/start通过。评估job a3cd77aba2bb，runner PID99954/start333444832，两个子进程99955/99956存活；输出train002/step002000/eval/task040/eval001。V0_0/N1.7 Task40，原协议10回合、实例0/1、seed0..9、4090 GPU0双环境；A100 GPU0共享隔离服务8045，PID4192226/ticks1432550682，state=ready，完整checkpoint SHA匹配。备注实际保存。仿真日志已有CFFI初始化，尚无完成原生回合，不宣称任务成功或模型动作已开始。 |
| 核实作业并记录交接 | 已完成提交核对；闭环结果待产出 | 提交后train002仍running3650/6000，原rank0PID3745128不变；train003及预检仍queued/0步。保留原训练与队列，不创建未来checkpoint watcher或额外训练。新服务只供本次评估，评估终态且无依赖后经工作台释放8045；不停止归属不明服务。下次检查以原runner终态/后续定时巡检为触发，建议05:30本机时间检查进度与异常。 |

运行身份与提交回执：workflow/train002-step2000-receipt.json。独立推理local options因本机缺少远端train001/job.json返回400；本次权重实际位于A100且其options正常，沿用A100原工作台入口，没有修代码或重启HTTP。首次60秒preview客户端超时未提交进程，后续330秒等待通过完整权重及13GiB优化器状态校验。首次start因新增task/plan未同步被拒，核对远端manifest差异只有task.md和plan-v028.json后通过原/api/training/sync同步；执行代码完全一致，live digest468f81ce847cf00f38769f839c1b76a8da6dd4656e7d9e47a53ad5120caa8e39，训练/排队快照保持原值。随后重新preview/start成功，没有重复服务或评估。
# Plan v032 — Epoch and fixed-validation parity (2026-11-30)

> 当前动作：Epoch与固定验证功能已上线，两个真实checkpoint验证及页面回显已验收。
> Agent Session：Codex / root；机器：4090工作台，A100执行；配置：原180/20、固定20×5锚点、seed42，不增加训练步数。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| Epoch与验证口径核对 | 已完成 | 2025原生验证每条预留Episode均匀取5个有效位置；N1.7的Trainer Epoch为预算比例。改为真实累计采样/训练帧数，明确有放回语义，另展示分片调度epoch。 |
| 固定验证执行与记录接入 | 已完成 · 200/200样本 | train002/step6000与train004/step2000各20Episode×5位置完成；样本、噪声/时间、训练统计量和数据摘要完全一致。FM MSE分别0.02723137/0.05387859，归一化动作MAE分别0.06387446/0.10631493。不同训练预算不据此判断scheduler优劣。 |
| 共用Epoch与验证展示 | 已完成 | Python58passed/7skipped；Node25passed；Firefox三Benchmark切换、预览编辑失效、固定验证提交隔离、5屏宽通过；原队列/续跑浏览器通过。修正旧浏览器测试未操作新共用确认窗口的问题。 |
| 上线与真实验证验收 | 已完成 | 仅重载HTTP并经原sync发布，冻结验证源码91e9f486...；作业20261130-130418-9b7842a9/20261130-130652-72765c9e均complete。live Firefox真实显示Epoch、验证结果及六机构误差，1440/390无横向溢出。最终Python60passed/7skipped、Node25passed。train004原rank0PID822490未变，核对2189/6000仍running。 |

预览修复采用已登记原生Python做Arrow检查；首次worker缺本地HF缓存、第二次标签误入RTC分支，均保留失败记录，补环境和观测/标签隔离后成功。无新训练、无推理端口、无权重副本。每次实际样本计算约48–50秒、CUDA峰值6427708416bytes，含加载约101秒；终态资源已释放。验收回执：workflow/epoch-validation-acceptance.json。

原自动归档已将train002真实验证写入training_report.md及证据；此次GitHub发布遇TLS握手错误，本地归档成功，既有timer后续仍会重试。当前提供checkpoint检查/启动/停止验证及结果展示，不宣称已实现保存点自动触发验证；其他历史checkpoint统一验证与v030闭环义务仍待完成，不将功能验收当作Baseline能力验收。

# Plan v033 — actual traversal Epoch and clear primary Loss display (2026-11-30)

> 当前动作：真实 Epoch 口径与清晰 Loss 页面已上线，CPU、共享浏览器及线上只读验收通过。
> Agent Session：Codex / root continuation；机器：4090工作台、A100控制面；计划提交85b6a47。
> 本次新增训练0、GPU验证0、推理端口0；未修改worker、采样器、科学配置、历史记录或checkpoint。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| epoch-boundaries | 已完成 | 核对原生单数据集调度：全部分片打乱后逐个消费再循环，并非独立有放回随机抽取。使用真实初始化日志与全rank已消费cursor核对完整遍历，预取不计；跨轮日志Loss区间不混入轮均值。v032“采样等效Epoch”展示和相关有放回描述被本节纠正，原始证据保留。历史缺少游标/日志显示未记录，不补造。 |
| loss-display | 已完成 | 共用页面顶部仅Step、Epoch、训练Loss、验证Loss；训练与验证各自曲线，验证绑定checkpoint步数，未验证不补值；学习率/梯度/分部件Loss及Epoch明细/验证操作默认折叠。无完整轮时不提供完整Epoch均值曲线。 |
| acceptance | 已上线并验收 | Python60passed/7环境相关skipped；Node25passed；共享Firefox三Benchmark、五屏宽、预检与请求隔离通过，全部写请求拦截。线上Firefox实际显示train004第1轮/已完成0轮、训练Loss0.047600(step6000)、验证Loss0.026741(checkpoint6000)，1440/390无溢出，诊断折叠。 |

真实train004已完成6000步。日志记录567分片、580495个有效动作窗口起点；当前仍在第1个完整数据遍历内，完成0轮，不能把384000个已采样样本除以原始帧数得到的0.658当作完整Epoch。控制代码通过既有/api/training/sync发布，无HTTP或worker重启；最终live digest为0d2fd31957f46ac1ab5fefb104521d68da91b616d566ecdb3ebf17dc30f8f936，121files，2026-11-30T15:02:42。既有固定验证和闭环义务保持原状，本次未扩展实验预算，也不以Loss页面验收宣称Baseline能力合格。

# Plan v034 — training-detail latency optimization (2026-11-30)

> 当前动作：已上线并验收；不改变训练、实验结果和原始证据。
> Agent Session：Codex / root；机器：4090工作台、A100只读分析/控制代码；计划提交6c74102。
> 新训练/验证/服务0；没有停止或重启HTTP、训练、推理或仿真进程。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| profile-detail | 已完成 | train004/6000步的HTTP响应88117395bytes，TTFB12.617s、总12.642s。A100 cProfile：detail1.479s、其中原始JSON解析1.092s，输出JSON序列化另1.206s；单纯模块导入0.020s。原响应包含每步全部rank及重复参数名/更新调试记录。前端缓存从请求发出时起算9秒，慢请求可被重复发送；定向测试先复现这两个问题。 |
| remove-bottleneck | 已完成 | 详情只传每步标量、分组Flow Loss和紧凑游标，保留全部6000点；真实Epoch在投影前继续用完整全rank记录计算。原metrics.jsonl及现有证据ZIP保持完整。共用前端在途请求不因9秒TTL过期，缓存有效期从完成响应起算；失败可重新查询。未增加新服务/缓存守护进程或修改冻结worker。 |
| acceptance | 已上线并验收 | Python61passed/7环境相关skipped，原始证据ZIP不变的追加测试通过；Node适配器25项和详情请求2项通过；共享Firefox三Benchmark/五屏宽及读写隔离通过。线上接口连续三次2.409/2.402/2.340s，响应4293169bytes（减少95.1%），6000点、最近Loss0.0476和Epoch1/完成0保持一致。线上Firefox选择train004到完成渲染4296ms，指标含验证Loss0.026741；所有线上操作只读。 |

通过既有/api/training/sync发布，live digest80741475e14882835154427d1af85e9cc5ce94cb216013d051d7c9f5fb01dea7，122files，2026-11-30T15:12:23。浏览器冷加载还包含作业/配置等初始化，4.296秒不等同于2.3–2.4秒单详情接口时延，不承诺跨网络固定耗时。测试临时CPU/browser目录由测试生命周期自行回收，无正式数据或checkpoint删除。

# Plan v047 — 2026-12-01 authorized overnight Task40 diagnosis

> Agent Session：Codex /root；控制端4090，训练及共享推理A100，仿真4090。
> 当前动作：Train005正式单卡与Train007正式双卡worker均实跑，optimizer step推进；两组6000步闭环实跑。
> 完成量以 workflow/night-20261201/state.json、trainNNN.json 及 night-20261201-report.md 的最新巡检为准，以下为启动阶段记录。
> 身份：B1K-2026 / V0.0，run005与run007沿用已有正式训练预约，无test/experiment编号；两项预算各6000步，完整保存2000/4000/6000。

| 计划阶段 | 状态 | 实际证据 |
| --- | --- | --- |
| resource-audit | 已完成 | 核对main、Train005至Train020的全部预约/历史预检和真实GPU。A100 GPU3由其他robotwin作业占用，保留；本次GPU1用于Stride8，GPU0/2用于末技能及兼容共享推理。UUID、实时显存和磁盘见巡检resources.json；不停止既有阶段物理认证。 |
| stride8-training | 正式训练实跑 | Train005/preflight007按原6000步cosine调度完成50→60严格恢复。原单卡正式门禁错误已用最小修复b171e19修正，未改变模型或训练采样；70passed/1skipped。正式run=b1k2026__v0__v00__train005，经原持久队列自动启动，PID2313015；01:20已244步，实际分片0→1及后续切换、有限梯度、七模块非零参数变化均已核实。 |
| last-skill-training | 正式训练实跑 | 旧preflight001与当前源码指纹不完全匹配，保留并执行必要preflight002；2→4步双rank严格恢复，最终checkpoint SHA35d9e470505c84aec26ef32d9148b196f6078383c3e23e32997c5fb6aed6a623。阶段验证job20261201-011216-41ffbd14完成100样本，FM1.06367291；仅为工程验收。正式同配方2×8×4=64、末技能continuous、原完整语言及动作，正式6000步。首次提交因其他会话official_stage_store.py修改尚未同步明确被拒，确认jobs及绑定回执后通过原sync重新预览并仅重试一次。正式queue PID2344497、torchrun2345498、ranks2345591/2345592，已核实真实step8且继续推进；请求与submitted绑定回执保留。 |
| fixed-validation | 既有10个checkpoint全部完成 | 新增6个缺失验证并复用已有结果；Train001/002/004各2000/4000/6000及Train003有效2000，每个100样本。全部样本SHA cc65cc92400a9f8c5563a0eb095d6fc5ad109384259ece885d0b2119a7d7c88e，噪声/时间SHA f7d3d1618e3bdf02e5e8e01c681b30ab34207dfa214e8318f8ac3cdf6312cdd4，统计量SHA88ee2441124b0a291e721a376e21aada31dd6eb1bbe479cf931a92355cfa2bab。完整物理MAE/MSE与归一化指标已保存。新训练保存点由定时客户端调用原验证preview/start；阶段结果独立。 |
| full-task-evaluation | 两组实跑；既有有效回合复用 | Train001/6000原job56ac5af61a60有效10回合、成功0，复用不重跑。新增Train002/6000 job9b74a2809c8f、Train004/6000 jobaa3048f2f69f；各实例0/1与相同seed顺序、10回合预算，TE开/RTC关、原动作窗口及1.5倍超时，录像保留。共享服务8062/PID2295941、8064/PID2310512；仿真已连接，尚无完成回合时不报告成功率。新Stride8保存点在固定验证完成且当前闭环释放后按原接口评估；不派发未认证阶段模型闭环。 |
| night-report | 持续更新 | night-20261201-report.md为统一报告，workflow/night-20261201/trainNNN.json保存逐1000步分组Flow、吞吐/显存/等待、真实Epoch与样本等效Epoch、验证原值和hash。历史缺失值保留null，不把预检算正式训练或把Loss下降算操作成功。 |

沿用 scripts/v21_overnight.py 的一次性WorkBench客户端及systemd巡检模式，新增仅限本次任务的 scripts/b1k2026_night_20261201.py；GPU进程仍全部由工作台创建和管理，不新建训练框架或私人GPU队列。用户级timer memory-vla-b1k2026-night-20261201.timer每120秒触发、Linger=yes，退出Agent不影响训练或后续固定验证。每次查询真实UUID/游标/梯度/参数更新及磁盘；提交前preview，发送前落盘，模糊回执不盲重发；仅关闭本任务身份匹配且无消费者的推理服务。工作台原归档timer继续生成每run报告。队列及巡检CPU测试通过，不启动额外GPU性能测试。

01:26巡检：Train005正式409步，Train007正式71步，全部rank真实参数更新、有限梯度及真实分片切换已核实。启动时报告及原始指标摘要固定快照：workflow/night-20261201-startup-report.md、workflow/night-20261201-startup-evidence.json；后续实时报告仍由timer更新。当前self-trained评估接口要求engineering_only=true，沿用已验收的完整任务原协议开展研究对照，未去掉门禁或声称已获官方Benchmark完整认证。

仍运行的训练不在清晨截断、不缩短scheduler。所有其他活动任务、冻结源码及正式权重保留；新主线仍为v047，无新方法版本、Git分支或worktree。

# Plan v049 — Task40开门专项（2026-12-01）

> 当前动作：研究配置、真实阶段ID及目标设备已有采样审计核对完成；等待总调度冻结训练编号、A100-A与seed。
> 完成量：只读核对完成；GPU预检0/4、正式训练0/6000；本任务新增GPU作业/推理/闭环均0。
> Agent Session：Codex /root，2026-12-01开门专项；机器：4090控制端，目标A100-A尚未映射到UUID。
> 代码版本：读取时main HEAD a093b81b6cd5ead0ec5f62c91034d633fbe30f22；控制面live摘要c7dab3a2bfe2281eb9de5615c0a32ce226d99cc8fa7ef9e04d60e7f301d11f79。共享工作区其他修改保留；本次只新增任务记录，未同步或重载服务。
> 配置：workflow/open-door-recipe-draft.json；依据：workflow/open-door-evidence-20261201.json（14:24:15 +08:00）。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 开门专项身份与调度冻结 | 受阻 | 本任务run_id、A100-A host/index/UUID与统一seed尚未由总调度冻结；006只有历史工程映射，无已核实的受保护释放回执；010亦有历史预检。工作台建议train021仅是候选，不占号、不创建正式目录。 |
| 开门阶段与目标设备数据审计 | 只读核对完成；最终配方待复核 | 实际train007绑定registry中200条skill_1全为open door，稳定ID task040_8f4e844fcf43。A100只读preview训练89882窗口/180条、验证8708窗口/20条，示教覆盖100%；stride1、原16动作域，manifest与registry摘要记录。execution_verified=false，不能当工程验收通过。 |
| 开门单卡配方与严格恢复预检 | 待开始 | train007原2×8×4=64；单卡草案1×8×8=64，继承实际冻结/优化器/dropout等，需最终配方暂停2恢复4及阶段验证，不复用双卡凭证。 |
| 开门专项6000步正式训练 | 待开始 | 6000步、LR1e-4 cosine5%warmup、独立通用基座、保存2000/4000/6000；身份/资源冻结及匹配预检前不提交。无job ID。 |
| 开门固定验证集结果 | 待开始 | 沿用20条阶段固定验证协议，对实际保存点验证；专项loss单列。 |
| 开门训练权重与报告归档 | 待开始 | 尚无本任务checkpoint或训练报告；保留所有计划内权重及必要严格恢复状态。 |
| 交接统一评估 | 待开始 | 完成后交2000/4000/6000实际ID/路径/SHA和报告，优先6000；本Agent不启动闭环。 |

下次检查触发：总调度发布编号/A100-A/seed冻结记录后，重读最新计划、实际jobs、GPU UUID及资源，执行原工作台同配方预检。当前不安装watcher、不自动选卡或选号，所有其他活动作业与原train007保持原状。

# Plan v052 — 开门专项存储解阻与实际启动（2026-12-01）

> 当前动作：存储解阻；开门预检4/4、严格恢复及100样本阶段验证通过。正式job b1k2026__v0__v00__train006已于15:23:44提交、GPU1 worker754128实际更新至26/6000；七组模块有真实更新、全局梯度0.127926有限，当前26.87samples/s。6000步预算持续运行，不作训练完成或操作成功结论。
> Agent Session：Codex /root；main提交347b799；控制端4090、A100 GPU1 UUID GPU-a9b38e95-c9d0-2d81-d4cc-793682058936、seed42。本次不删除任何权重或停止其他作业。

| 计划阶段 | 状态 | 实际证据 |
| --- | --- | --- |
| 开门专项身份与调度冻结 | 已核对 | V_0_0 / b1k2026__v0__v00__train006；GPU1、seed42；旧006归档及编号门禁证据沿用v051，不重复删除。 |
| 开门阶段与目标设备数据审计 | 已与实际启动核对 | 相同manifest/registry；实际单卡初始化88分片、89882有效训练窗口；180/20、stride1、全16动作和原任务语言保持。 |
| 开门单卡配方与严格恢复预检 | 4/4及最终阶段验证通过 | 15:10:43.192731原Workbench提交job b1k2026__v0__v00__train006__preflight002、queue PID718261，首次worker718265。1×micro8×accum8=64；完整暂停2、worker释放，同身份恢复537项optimizer entries/max_step2、scheduler epoch2、RNG及采样cursor offset128后推进4/256样本；七组模块均有非零参数变化。step4全局梯度0.3486105有限、单步2.345s/27.29samples/s、峰值36.92GB（短预检非正式吞吐）。完整step4 SHAa98ba6cf449b9aaddd02b37f8d0313cd9c79888bc9350332e27b304e07ba3bac；step2 SHA97980e42a42057de1014324abcc67ed76c37a80872dee09e8eca5c596f830858。最终阶段固定验证job20261201-151918-9791e3b8 passed=true、20条/100样本、FM1.0631699803。恢复和模块更新见workflow/open-door-startup-evidence.json，验证与正式提交见workflow/open-door-formal-submission-evidence.json。 |
| 开门专项6000步正式训练 | 正式实跑26/6000 | 原preview通过完整门禁后，15:23:44.622139实际job b1k2026__v0__v00__train006、queue PID752909、worker754128。GPU1/seed42，独立通用基座、6000步调度、保存2000/4000/6000不变；正式recipe SHA52f069646885d9f6f49cdc92351ed487fec716471429819b561c29324f70bb6d；冻结snapshot d3cde638b33fdd4e3c3e5d36f05f062ef3b16963116aaac4c4b3a1b808d528f9。实际有限梯度/七组非零更新及GPU证据见workflow/open-door-formal-running-evidence.json；初期26.87samples/s，不承诺整程速度。 |
| 开门训练权重与报告归档 | 已接入持久监管 | 原memory-vla-b1k2026-night-20261201.timer active、每两分钟巡检，加入006进度/梯度/游标/断点及固定验证，验证只用GPU1，满则等待。接收模糊回执不重发。实际权重及报告写workflow/open-door-handoff.json，6000优先。8项CPU巡检回归通过。 |
| 交接统一评估 | 待完成 | 所有2000/4000/6000及必要恢复状态保留；本Agent不启动闭环、不把训练完成当作开门成功。 |

工程能力复用已复核train007双卡、train008单卡8×8的前后向/严格恢复证据；本任务按用户已批准的与实际开门阶段一致的工程预检和目标设备数据审计执行最小4步，未追加性能测试、未修改公共训练框架或物理评估。本次同步live摘要1b91b5c737e84e51bf2477b8f7987ce5da77c00bd9c60b702f4411668a865a0f（15:08:38）；当前作业沿用冻结快照。

# Plan v051 — 开门专项身份冻结与实际容量阻塞（2026-12-01，历史已解除）

> 当前动作：用户已指定006、A100 GPU1与seed42；完成旧006真实清理回执、空编号目录、进程与GPU核对，完成同配方Workbench预览。等待存储容量解决。
> Agent Session：Codex /root，4090控制端及A100只读资源核对；计划提交85e3a96；main，不创建分支或worktree。
> 完成量：GPU预检0/4、正式0/6000；新GPU作业0、闭环0、本次删除0。身份与seed不再受阻；没有训练job ID。

| 计划阶段 | 状态 | 实际证据 |
| --- | --- | --- |
| 开门专项身份与调度冻结 | 已完成 | V_0_0 / b1k2026__v0__v00__train006，用户指定GPU1 UUID GPU-a9b38e95-c9d0-2d81-d4cc-793682058936、seed42；GPU1仅32MiB/81920MiB，无训练占用。 |
| 历史006受保护归档清理与编号核验 | 已核实既有清理及新预检门禁 | 原006/preflight001于11月30日19:55经受保护流程永久删除；真实回执SHA4cc96b9a…、验收凭证SHAf594a7cf…匹配，证据ZIP保留。现006空目录，无进程引用、正式job或残余权重。本次不重复删除。新006/preflight002同配置preview HTTP200，未创建训练输出目录。详见workflow/open-door-allocation-storage-audit.json。 |
| 开门阶段与目标设备数据审计 | 已有只读审计；最终GPU验收未执行 | registry稳定task040_8f4e844fcf43；180/20、89882/8708有效窗口、16动作、stride1、原任务语言保持。原始GET证据及manifest/registry摘要不变。 |
| 开门单卡配方与严格恢复预检 | 预览通过；磁盘阻塞 | 实际请求workflow/open-door-preflight.json：1×micro8×accum8=64，GPU1/42，暂停2恢复4，6000步scheduler。preview recipe SHA2df20462594a5752f877994df4e821467b5ed26407a01ea28beeff554a622a53；training_verified=false，不当作GPU验收。 |
| 开门专项6000步正式训练 | 未提交 | 实际请求workflow/open-door-training.json已准备。正式preview HTTP400，要求同正式预约的匹配预检，符合预期；不绕门禁。 |
| 开门训练权重与报告归档 | 待训练；磁盘容量不足 | A100 /nvme3实测62236196864字节空闲。同配方完整checkpoint25548106287字节，五个预计127740531435字节，本任务单独缺65504334571字节（约65.5GB），未计日志、余量及并发train008后续保存。原006已无可释放权重，不能靠重复删除解决。 |
| 交接统一评估 | 未执行 | 无实际checkpoint或结果，不自行启动闭环。 |

阻塞处置：保持用户批准的全部科学配方、完整断点保存及严格恢复状态，不删除其他作业权重、不改存储根目录、不启动无法容纳保存预算的训练。需先提供足够容量或明确指定可清理且无依赖的其他产物，再按资源管理受保护流程处理；容量解决后重新读最新计划、同步与核验源码/资源、同配方preview/start。预览回执摘要见workflow/open-door-preview-evidence.json。没有安装新的监控器或排入GPU队列；既有抓袋与其他作业继续运行。

### v058 02:51(+08:00)生产巡检

02:51(+08:00)有限巡检：008实跑6784/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效8（八次stage_timeout），关门7e25517e0311成功3/有效9（六次stage_timeout），均无效0、分别余2/1且仍running，未人工视频复核。8033四会话配额仍由两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:55:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。

类别：科研；主题沿用阶段拆解与低LR续训既有方案。唯一执行者Codex /root，仅经8765核对全部running、jobs/services/inference/checkpoint。开门PID3709502、GPU0/eval004，关门PID3709688、GPU1/eval005；008 PID2887761、A100 GPU0/原train008。原20k SHA匹配2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8；8033 ready，4会话仍预留。不重复提交、不解锁blocked；回执原子更新，night state/morning_report同步。真实逐回合录像及指标见reports/training/night-20261203/patrol-0251.json与.md；有限巡检后由既有timer继续。

# Plan v055 — 统一追加训练目录迁移（2026-12-02）

本轮为工程迁移，不新增 Train 编号、不启动 GPU。`workflow/plan-v055.json` 已登记主线：扫描 `continuations/append*`、受保护 preview/确认迁移、统一路径引用与 CPU/API 回归。只读核对显示 Train007 append001 已完成且训练 worker 已退出；Train009 的推理服务与评估仍在运行，但未引用 Train007 追加路径，因此 append001 可在 A100 远端再次通过迁移 preview 后处理。迁移代码保留旧 job/报告/哈希映射，目标冲突或活动进程会拒绝执行；尚未完成远端 preview/start 前不删除旧目录。

## Plan v057 — 统一追加训练目录迁移验收（2026-12-02）

迁移已完成：A100 Workbench 通过受保护 preview/confirm 将 `b1k2026__v0__v00__train007__append001` 的 `step009000`、`step012000` 归并到原 Train007 目录，累计 optimizer step 为 12000；迁移 digest 为 `40e87b7bdfbdbc80afa3e5fbd7b584e0cd747a791e2053a745dade325a9b76df`。Train007 现只返回一个正式训练实体，训练详情、权重索引和指标均使用 canonical 路径。step009000 SHA 为 `9f56a63bea98c05c41f52b58377590f1ff9e0478bbbb6f492e803d5ce1224f55`，step012000 SHA 为 `8f7fd3b27c7df4683a2f9a3903b1106188c66f6a7f38cc2a4a62a670e99ae975`。

本地同步的已完成 Train007 Step12000 阶段评估已从 `continuations/append001/step012000/eval/...` 安全移动到 `train007/step012000/eval/...`，并写入 `migration_archive/append001/evaluation-map.json`；原始 job/runner/evaluation 证据未改写。工作台恢复逻辑对终态历史记录 canonical 化，保留 `legacy_*` 和 migration reference；已停止的旧推理记录同样只在 API 展示层归一化，运行中的 Train009 推理/评估进程未中断。

源码已经由 `/api/training/sync` 同步至 A100 live deployment，digest `eabfa7c08c4c523edfdd5969cb06f5d67a34ff46d204b776b5aa7d2e61418292`，随后安全重载 8765 服务。CPU/API 回归 `85 passed`；未启动新的 GPU 训练或评估，未迁移的其他追加记录保持原状并继续由活动/归属检查保护。

补充巡检：对活动 `b1k2026__v0__v00__train009__append001` 执行只读 migration preview，工作台返回“追加训练或其评估仍在使用，暂缓迁移”；因此该记录不在本轮迁移范围，训练与评估继续保持原冻结路径。

## Plan v058 — 2026-12-03夜间自动科研闭环首次接管

03:23(+08:00)有限巡检：008实跑7344/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，成功0/有效4、无效0、剩余6；seed42–45均stage_timeout534步，未人工视频复核。8033 ready/PID2661336/A100 GPU3仍有开机依赖，保留；8034旧30k服务未操作。已完成开门0/10、抓袋0/10、关门3/10复用。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T03:28:23.731957+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0323.json。

本地Codex /root，main d6e3ce4，4090控制端，约02:10北京时间。科研主题沿用阶段拆解训练及009增加训练步数方案；工程为同步/归档/持久值守接入。完整启动回执、锁定SHA与阻塞见`workflow/night-20261203/startup_receipt.md`，唯一计划v058不改写。

eval20-open：ce825e6e0099（原20k/eval004、4090 GPU0双环境）运行中；eval20-close：7e25517e0311（eval005、GPU1双环境）运行中，各10有效预算。eval20-grasp复用b0ded3c75cd8：0/10有效、无效0、10录像；eval20-switch待资源就绪自动提交。原20k SHA2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8。

train008-continue已通过已有additional preview/start，真实run/job b1k2026__v0__v00__train008，PID2887761；6k→12k、Batch64、constant1e-5/warmup0、9k/12k保存，保留完整状态；首50个真实lr_used待核验。train009-correct：错误append001安全暂停33766并释放GPU，但从原20k正确回退被既有continuation冲突拒绝，局部blocked。train006-continue：既有Batch32与v058不符，实际lr_used1e-5，已设置累计12k完整保存暂停，不能当作合规Batch64续训或解锁其评估。007已complete12k，不追加。

eval-old30复用已完成f16ea76cebe4的10回合/10录像，不重跑。ada-check：现有推理入口未开放且阶段preview缺失部署registry，未启动GPU，局部blocked；NVMe2跨盘兼容未验收，未采用软链接发布或删除权重。

sync-accept：archive15项、coordinator7项CPU回归通过；CLI隔离无GPU回执成功。Git-sync的2失败1错误均因Git2.34不支持规定merge-tree预检，保留局部阻塞。Git同步/归档timer已启用；新每3分钟night-coordinator unit已配置，900秒有限巡检、patrol.lock排他，接管旧v047 timer（旧服务已退出、现有GPU作业保留）。最终实际激活与首轮运行由night专用state/status续记。08:00后不派发，08:45云端汇总；本次接管不是整夜完成。

### v058 02:26(+08:00)生产巡检

02:26(+08:00)有限巡检：008实跑6326/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch64，6001–6050首50步验收保持通过；9k/12k未发布。原20k开门ce825e6e0099成功0/有效2（两个stage_timeout），关门7e25517e0311成功1/有效4（三个stage_timeout），均无效0、分别余8/6且仍running；未人工视频复核。8033四会话配额仍由两双环境评估预留，开机waiting，retry_at=2026-12-03T02:30:00+08:00。本轮GPU提交/修复0，已完成与blocked沿用；006 paused12000、009错误append paused33766、007 complete12000且worker均退出已由jobs复核。证据见reports/training/night-20261203/patrol-0226.md及.json。

有限巡检通过8765核对全部running、services、推理服务和checkpoint，作业归属/输出与reports/training/night-20261203/patrol-0226.json一致。开门PID3709502/GPU0/eval004，关门PID3709688/GPU1/eval005；两者checkpoint SHA与锁定原20k一致。已有blocked不自行解锁；保留其他会话未提交代码，本轮仅提交执行记录，退出后由既有timer继续。

### v058 02:20(+08:00)生产巡检

本地唯一执行者Codex /root，读取main 8bdc2a0；计划SHA256匹配，类别科研，主题rg-v00-stage及既有方案归属沿用。8765核对全部running节点：train008-continue（a100:b1k2026__v0__v00__train008，GPU0，PID2887761，worker_alive=true）6215/12000，实际lr_used1e-5、Batch1×8×8=64，首50步验收保持通过，9k/12k尚未发布。eval20-open（ce825e6e0099/PID3709502，GPU0双环境，原20k/eval004）成功0/有效2，两个stage_timeout；eval20-close（7e25517e0311/PID3709688，GPU1双环境，eval005）成功1/有效2，一个stage_timeout。两评估均running、无效0、各余8，物理判据结果未人工视频复核，具体录像和SHA见reports/training/night-20261203/patrol-0220.md。

eval20-switch仍waiting：8033 ready/PID2661336，两个双环境占满connection-v1的4会话配额，retry_at=2026-12-03T02:23:00+08:00。未preview/start，无新增GPU操作或修复。006/009/Ada/Git局部blocked保持，已完成抓袋及旧30k复用不重跑；008未完整12k不解锁评估。回执原子更新，night state/morning_report同步，有限巡检后退出，后续由已有timer处理。

### v058 02:15(+08:00)生产巡检

本地唯一执行者Codex /root；8765只读核对真实jobs/services/inference及checkpoint，计划SHA256匹配6ba01e01e54069087132e5d0a53a3922f3b669d5a89a0d5b381b178b55197578。沿用阶段拆解训练主题rg-v00-stage及已有方案归属；本轮未创建作业或修改科研配置，其他会话开发修改保留。

| 节点 | 状态 | 本轮实际证据 |
| --- | --- | --- |
| train008-continue | running | a100:b1k2026__v0__v00__train008，GPU0，PID2887761，6125/12000，worker_alive=true；1×8×8=64，6001–6050共50条lr_used全1e-5，首50步验收通过。constant/warmup0、Adam/RNG/cursor retain及9k/12k保存策略保持；当前发布仍6k。 |
| eval20-open | running | ce825e6e0099，PID3709502，4090 GPU0双环境，原20k/eval004；有效0/10、无效0；不把录像文件出现当成完成。 |
| eval20-close | running | 7e25517e0311，PID3709688，4090 GPU1双环境，原20k/eval005；成功1/有效1、无效0、余9，物理判据结果尚未人工视频复核。 |
| eval20-switch | waiting | 8033 ready/PID2661336，connection-v1最大4会话，现有两个双环境评估占满配额；02:18+08:00重查，余量足够后核对认证stage并沿现有preview/start，不扩回合预算。 |
| train006-continue | blocked | 已paused12000、worker_alive=false，完整断点SHA202f0e9a7d9879bd5ea99edaeeb56edac0bb69064b73169c2379524f7170f8ed；实测Batch32，不计合规完成，不自动续跑或解锁eval006-12k。 |

原20k SHA2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8；008父6k SHA7c7fc07a1db6c09bd329b3dfab44a9aa2c4c981e572dbc266377b293e79095c9均与真实接口一致。009错误append保持paused33766、007complete12000；其他blocked不重复尝试。阶段抓袋与旧30k复用，不重跑。本轮GPU提交/修复0；状态/回执见workflow/night-20261203及reports/training/night-20261203/patrol-0215.md。退出后由现有timer继续，不等待GPU完成。

# Plan v059 — MemoryVLA Control 正式 MCP 接入（2026-12-03）

> 当前动作：正式 MCP 已由 systemd 用户服务运行于 `http://127.0.0.1:8767/mcp`；工作台只读验收通过，CloudCLI 因独立 JWT 尚未配置而保留受阻项。
> Agent Session：Codex / root；机器：4090；代码版本：`630e1ed`（合并后 `9f7cd72`）；计划：`workflow/plan-v059.json`。
> 资源：新增 GPU、训练、推理、评估、模型或 UI 作业均为 0；未修改 CloudCLI，未创建 Git 分支。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| mcp-implementation | 已完成 | 新增 `workbench/mcp/{server.py,workbench_client.py,cloudcli_client.py,requirements.txt,README.md}` 与定向测试。使用官方 Python MCP SDK/FastMCP、stateless Streamable HTTP、loopback 监听和固定 `memory_vla` 项目范围；写接口要求 `request_id` 并持久化去重回执。`8766` 已被无关服务占用，正式端口为 `8767`。 |
| local-acceptance | 部分完成 | 正式进程发现 8 个工具；`get_resources`、`get_experiments`、`get_results` 均通过，读取 3 个设备、2 个活动任务及最近评估数据。8 项单元测试、`py_compile` 和 diff 检查通过。CloudCLI 凭据文件 `~/.config/memory-vla-mcp/cloudcli.jwt` 缺失，`list_agents`、`get_agent_messages`、`create_agent`、`send_message`、`stop_agent` 均明确返回 `cloudcli_auth_unavailable`，未创建会话或执行任务；未降级认证。 |
| tunnel-cutover | 受阻，等待用户重启 | 现有 tunnel PID `4188016` 仍运行 `--embedded-stateless-mcp-stub`，其安全凭据只存在于该进程环境，未读取或复制密钥。正式启动与测试模式回滚命令已写入 `workbench/mcp/README.md`；用户需使用现有 `CONTROL_PLANE_API_KEY` 的 `env:` 或 `file:` 安全引用，以隧道 ID `tunnel_6b10d82bbe748191b0ffbb500dd249c7` 重启并指向本机正式服务。 |

## Plan v069 — 008不同held-out起点与Radio同权核对（2026-12-03 20:54+08）

接续v068，Codex /root单执行者。科研归属 `rg-v00-stage` / `rg-v00-stage-bag`；来源认证工程归属 `rg-eng-eval` / `rg-eng-stage`，基于现有主题复用，不新增训练号。主线、依赖、验收见 `workflow/plan-v069.json`。本轮benchmark工程job尚未写入图谱链接，未伪造不支持的record类型。

| 节点 | 实际状态 | 证据/限制 |
| --- | --- | --- |
| sources | 已筛选5个不同validation来源，合格仍仅1个 | 8180/8182/8184/8186/8188，对应instance280/282/284/286/288；原始场景/阶段state摘要不同，但不是2026兼容/原动作成功证明。8180既有官方认证复用，不重复14回合、不算新泛化。 |
| certify | 实际提交1个，认证失败 | 8184工程job `20261203-204346-f05420bc`，20:43:46创建，4090GPU1，worker PID446255。正式preview后start超时，已按jobs对账，未重试。3495/3495原动作完成；20:54 state=failed，certified_stage_ids=[]。抓袋1296帧门未开，1997帧仍未持袋；skill_3前置/原动作成功/稳定性门禁未通过。未放宽门禁、未发布bundle、此作业不计模型分母。 |
| evaluate | 尚未提交新的008多起点模型评估 | 新增认证通过来源0，现有仅8180；无法凑3–5。现有精确官方HDF回放入口和manifest只支持8180，其他候选为2025 audit raw，不能冒称2026精确状态。当前正式download-options未提供其他held-out HDF固定revision/摘要配方；需要按现有资源流程补充精确官方资源及逐来源回放，不能通过重复8180代替。未盲跑更多相同失败恢复链路。 |
| release-idle | 已完成 | 确认无依赖后正式 `/api/inference/stop` 停止00925k A100GPU2:5582/PID157843；HTTP超时后jobs核实stopped，未重复提交。5580/5583保持ready。 |
| retain009 | 原训练和30k评估继续运行 | 20:54训练30496/40000，PID3909103，GPU3，worker_alive=true；未改参/重启。30k `c24833597ad6` GPU0双环境，wrapper436225、runner436227/436228，A100GPU2:5580/PID546266；30k SHA `2b2b19e095068c1c484e3459a7773b4197fb924d0ff76f29db3850f44f33291d`。实例[0,1]各5次不是10实例；保留作业和有效产物。原生指标尚未就绪，不能报0有效。40k保持人工决定。 |
| radio-audit | 已归档，未启动新回合 | 当前v3 loader读取tasks.parquet得到 `turning_on_radio`；已有失败批次为generic或长描述，150k当时metadata revision尚缺，不能断言其训练prompt。OpenRAL默认int4及短提示，与本地BF16有差别，且未证明同SHA/成功。详见 `workflow/radio-same-weight-audit-20261203.md`。 |
| receipt | 部分完成/受阻 | 00812k SHA `9ee7c3409820916d3594422fd1b97ab8fd3e3559e40c60bc1a5e8fdabf744e3c`，A100GPU2:5583/PID206403 ready；本轮未新增模型视频，不能提供虚构的多起点回合清单。工程原始证据在 `outputs/benchmarks/web/20261203-204346-f05420bc/`。 |

最小代码改动：restore_workbench/restore_probe允许非8180的已审计validation来源按完整原动作预算执行native认证；stage_bundle增加按来源独立指针，保留默认8180与所有物理/哈希门禁。未变更stage_scene/stage_states/stage_certify/官方回放，未重启8765；认证入口已实跑，stage_bundle新增读取路径未声明已热加载。CPU定向验收7 passed、6 subtests。用户默认多实例/先视频核查要求已写入现有 `docs/workbench/agent.md`；`.agents`只读，未改skill。`.git`只读，git status触发LFS临时文件写入被拒；未提交/推送/新建分支，未声称发布。

# 2026-12-03 v070：精确多起点与标签链路（执行中）

单Agent；类别分开：状态恢复/标签检查为工程 `rg-eng-eval/rg-eng-stage`，008闭环为科研 `rg-v00-stage/rg-v00-stage-bag`。计划 `workflow/plan-v070.json`。保留009训练，40k评估人工决定，不新增训练。

- 纠正目录名推断：本地audit目录虽含2025，8180实际HDF SHA与官方2026清单相同；不再将目录名当不兼容证据。8182/8186/8188本地已有HDF及源episode映射，远端同字节未证明，所有新报告保留 `remote_official_identity_verified=false`。
- 精确边界工程采集：8188 `20261203-221922-920e9b25`（GPU1，PID515475）、8186 `20261203-222028-5fadcfeb`（GPU0，PID516885）均complete。使用官方DataPlayback初始化后原始边界state，prefix control actions=0；不是模型结果，也未认证物理可执行。
- 已正式提交短段认证：8188 `20261203-222704-0954cb47`（GPU1，PID522557，start365637220，891:1133）、8186 `20261203-222927-c0bafdd0`（GPU0，PID525002，start365651526，1608:2093）。原有roundtrip/stability/前置/原动作成功门禁不变，尚待真实报告。
- 8182采集preview通过时GPU1可用34429MiB，但start返回400；源码已核实为同卡已有快速验证互斥门禁，不绕过，不重复提交。等本次工程作业释放后再走正式preview/start。
- 逐环境来源补充：原入口强制同snapshot且两路均读取第一路instance；最小修改允许同卡共享推理的两个不同已认证来源，各子计划保留独立source/bundle、暂停恢复逐子核验。针对性CPU验收31 passed、6 subtests passed；未改变物理认证代码/阈值，尚未重载该部分服务。
- 008真实7帧标签编码/解码最大误差2.02e-8，wrapper派发误差2.98e-8；相机/state/time映射测量及覆盖缺口见 `workflow/label-chain-20261203-v070.md`。CPU数值检查不是完整服务物理闭环。
- 22:35左右实际009 correction001为32634/40000，原PID3909103/GPU3仍running。30k `c24833597ad6`已complete；原推理5580已stopped，008 A100GPU2:5583 PID206403 ready。旧25k5582已stopped，无需重复回收。30k实际301/302各5，不称10不同实例。
- Radio续查补记转换源码实际传task_name；仍未取得150k原训练任务元数据身份，未追加重复回合。`.git`只读，未声称提交；其他会话已有改动保留。Skill目录只读，视频优先与多实例默认已落现有执行手册。

22:39增量回执：两份首次认证均未通过，8188/8186唯一roundtrip差异是popcorn particle_counter（263→259 / 263→260），两者物理稳定性/初始前置通过，原动作均0步，故没有模型结果。上游MacroPhysicalParticleSystem在计数减少时删除前部粒子、旧编号保留；新采集边界在load_state前逐系统调用公开reset，保证记录状态在空粒子分配器中加载，未修改任何比较/容差/成功判据。首次旧证据完整保留。8182新采集正式job `20261203-223811-640cad8b`，GPU1/PID532605/start365703942；preview42321MiB，已确认running。HTTP仅进程重载到PID533823、KillMode=process；HTTP200，独立采集worker PID不变且监管恢复。逐来源双环境控制逻辑已加载，尚无新增模型评估。

00930k原生JSON核验：`c24833597ad6` complete，10条有效原生结果、0成功、均4857实际步/timeout；301、302各5条，10份MP4在该eval001/env01|env02/videos。待人工视频核查，不根据指标自动定性行为。旧重复实例限制保留，不改写记录。

22:41只读A100验收：GPU2 UUID `GPU-996ed9bb-ef43-12e7-2d63-be949b64988b`，used6777/free74376MiB；GPU3 used36299/free44853MiB，009 PID3909103从12:44:58持续运行，008服务PID206403从17:18:51持续运行。新增工程仿真只在4090。8188修正重采真实job `20261203-223948-f358754e`，GPU0/PID534444/start365713596，启动前47208MiB可用。

008训练量原生产物只读补证：12k optimizer steps，1×microbatch8×accum8=64，180训练episode、原数据583195帧、阶段有效anchors68665、stride1。768000累计样本对应11.1847倍anchor计数，仅为名义暴露比，不冒称采样器实际epoch数。9001–10000/10001–11000/11001–12000各1000步平均flow loss为0.0136793/0.0129616/0.0126913。不能据此认定步数不足或保证续训闭环改善；当前不续训，不抢推理或009资源。

22:51：8182 frame1712、8188 frame891的新候选已实际保存；两者抓袋初始真值均open/on_bar=true、held/inside=false。8182 candidate的popcorn counter/实际数量均261（原错配已消除到采集端）。仍等待完整采集终态及新鲜原生认证，不把候选当作可执行快照。后续模型请求保存在 `workflow/train008-multistart-eval-v070.json`，**尚未提交**，不能称双环境评估运行中。

22:56：修正后的8182/8188采集均complete（961.72s/948.61s），candidate SHA分别 `443bf38efea7b66f65eab17cfd5ebd2b5ca7f1d112054dfbea5a90e595c48b4f` / `ae7a366e288132d10f92ce6a055d070451685e997d4a02dafc9a1332fea32228`。真实原动作认证已启动：8182 `20261203-225624-749955a8`，GPU1/PID546921/start365813181，477步预算；8188 `20261203-225624-a7a4046c`，GPU0/PID546930/start365813229，242步预算。preview分别42321/47223MiB空余。8182 start超时后按jobs+目录+PID对账，确认已提交，没有重发。两者非模型评估，认证产物未完成，不发布pointer。

23:03接续核验：上述两个工程认证仍running，工作台按PID及start ticks核验存活；报告results/failures尚空，初始passed=false不是终态失败。008 GPU2:5583/PID206403仍ready，HTTP健康200，原12k SHA不变。009原PID3909103/worker_alive=true，实际33278/40000，未重启/改参。00930k视频现有接口 `/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain009%2Fcontinuations%2Fcorrection001%2Fstep030000%2Feval%2Ftask040%2Feval001&path=env01%2Fvideos%2Fmake_microwave_popcorn_301_0.mp4` Range 0–0实测HTTP206。其余视频同目录env01/301、env02/302，rollout0–4；均待人工视频核查。

23:07原生产物终态：8182认证 `20261203-225624-749955a8` complete/639.03s，全部恢复/稳定性/前置/原动作成功门禁通过，实际387步达到抓袋成功（477步最大余段）；8188认证 `20261203-225624-a7a4046c` complete/596.12s，全部门禁通过，实际218步成功（242步最大余段）。没有放宽判据。通过现有stage_bundle CLI校验并发布各自独立来源指针，默认8180指针不变；bundle SHA分别 `f8ac08f659576e6b4669b482fe71605f87ff2f827c94471acb67887e784ca9f7` / `07a979fb498ef7991ab4873df309fb853ba66c57cdb8bd0ffd5129aabefa5887`。当前合格来源8180/8182/8188共3种，远端官方同字节身份未证明。

23:08:29科研正式启动：`814293ae6092`，输出 `train008/step012000/eval/task040/eval003`。同原12k SHA `9ee7c3409820916d3594422fd1b97ab8fd3e3559e40c60bc1a5e8fdabf744e3c`；4090GPU1单卡双环境，提交前42321MiB空余（满足用户32GiB下限），A100GPU2:5583/PID206403原服务。主worker553936，两路runner553943/553944均已真实创建、各自evaluator.log进入OmniGibson初始化；两路独立来源8182/8188、seed42/43，各1回合，控制步预算954/484。工作台回读running/planned2/recorded0/remaining2，尚未产生有效成绩，不能称模型成功。视频约定路径分别 `env01/videos/env01-ep8182-f1712-f2189-r001-a01.mp4`、`env02/videos/env02-ep8188-f891-f1133-r001-a01.mp4`，当前是预定产物，生成后才可播放；待人工视频核查。训练008已归属科研方案rg-v00-stage-bag（research-graph revision58），评估沿真实checkpoint继承，无重复训练节点。

23:09:34第四来源准备已实际启动：8186精确边界采集 `20261203-230934-76eb3bc0`，4090GPU0/PID556334/start365892257，preview47223MiB空余；复用已验证system.reset路径，不新增代码/改变认证门禁。start HTTP超时后按jobs+process.json核实running，未重发。此工程采集不是模型评估；完成后仍需独立短段认证，尚无自动认证/模型提交依赖，不声称已排队。目标10个不同来源尚未完成；不以8180重复回合补分母。后续：核对本批视频及原生结果，8186通过认证再纳入新来源；其余来源需沿相同来源核对与物理认证流程。

本轮必要代码已通过33项CPU测试、6项subtest；只扩展精确来源采集、逐来源bundle选择与双环境控制，不改变官方恢复/成功判据。`.git`/`.agents`只读，未提交Git、未改skill；科研默认和先视频核查已保存在现有docs/workbench/agent.md。标签链路和Radio具体证据/缺口见workflow内两个既有报告，不重复模型前向/Radio闭环；009原训练保持运行，未启动008续训或40k评估。

23:11交付核验：009原PID3909103/worker_alive=true，已推进33462/40000；008新job814293ae6092仍running，0已记录/2计划，两个环境日志均继续加载原生模块，未报终态。4090GPU1 used10751MiB、GPU0 used3534MiB；GPU1为两个模型评估环境，GPU0为8186工程采集，4090无新增模型推理。

## 2026-12-04 用户视频核查与轻量只读数值核验

用户已看00812k eval003两个视频，人工观察：对照eval001固定8180十回合动作几乎相同，两个不同起点的动作稍有差异、距离袋子更近，但仍向袋子右边抓。此为用户人工观察，不把图像右侧直接当世界轴，也不据此认定单变量因果。本轮仅读现成JSON/逐控制步日志；除本条记录外不修改代码/配置/作业，不启动仿真、训练或诊断。

eval003/job814293ae6092两回合均complete、valid=true、sequence_success=false、stage_timeout；8182实际954步，8188实际484步，逐步测量条数分别954/484。恢复后、首次模型动作前的初态（米，yaw度；8180取eval002/env01/r001代表同快照恢复）如下：

| 来源 | 机器人world xyz / yaw | 袋world xyz | 袋在base xyz | 初始右EEF减袋base xyz |
| --- | --- | --- | --- | --- |
| 8180 | (6.917991,0.173161,0.005307) / -51.702614 | (7.553576,-0.481612,0.976106) | (0.907677,0.093119,0.970875) | (-0.607545,-0.354243,-0.513121) |
| 8182 | (7.301428,0.394491,0.005347) / -85.044905 | (7.492738,-0.622261,0.976106) | (1.029504,0.103084,0.970697) | (-0.779956,-0.416800,-0.464785) |
| 8188 | (6.689863,0.339446,0.005320) / -52.402465 | (7.480059,-0.497651,0.976106) | (1.145301,0.115532,0.970827) | (-0.758499,-0.298028,-0.491984) |

base遵循现有测量代码+x前、+y左、+z上；袋相对base为R^T(p_bag-p_robot)，EEF误差为R^T(p_EEF-p_bag)，采用每步机器人朝向。world为场景固定坐标，不能把world负y直接称机器人右侧。最近已保存右EEF距袋对象原点：8182 tick300，0.165487m，signed base(-0.100060,-0.107569,+0.076176)m；8188 tick267，0.168177m，(-0.017032,-0.154820,+0.063437)m。两者最近点负y分别右偏10.76/15.48cm；参考8180 eval002/env01/r001最近tick265、0.224276m、(-0.084247,-0.206358,+0.024873)m。以上是对象原点距离，不是袋表面/示教抓取接触点误差，也不能代表整条轨迹始终右偏。三来源机器人平移/朝向/手臂初态与袋位置均变化，不是仅袋子单变量干预。

eval001十单元、eval002四单元均只有同一state_ref `native-state:52e021b77760486d95256c224021a0cda212a8d57b8ca9a9a3aacb6bac54c822`，同8180 bundle `20261201-020825-0ea0060c`，同12k权重；初态表列的是经过恢复/物理传播后的实际读数，非假设逐位完全一致。8186修正采集 `20261203-230934-76eb3bc0` complete、passed=true、918.19s，candidate SHA `9d3eacc03ffbfd7d08af8b954e1384974a786041b3022c324b8a3ad4b7bc6bf9`；未发现基于新采集的后续认证。旧认证 `20261203-222927-c0bafdd0` 仍failed（粒子counter不一致），不能用采集成功冒称认证通过。本轮未提交认证。

## 2026-12-04 11:27 v080：14k提交门禁阻塞，20k十态待原入口

科研/rg-v00-stage/rg-v00-stage-bag。GET正式auto-evaluation无008依赖；当前配置只支持单认证来源，不能原样表达原12k十来源配对，故未POST错误的重复状态协议。20k目标已在workflow/train008-20k-tenstate-prereg-v080.json预登记，**不是调度器依赖**；待20k完整发布后走原launch入口。14k同SHA无已有评估，推理preview成功（GPU2/5584，SHA b1a9a701…，TE on/RTC off），start被部署摘要门禁拒绝：`请先通过工作台同步 N1.7 源码，再预览并启动推理`。未更新5583使用的live目录、未绕过或重复start；核对无5584、无14k eval、无活动评估，**本轮未启动新GPU作业**。计划的四态及其余六态全部尚未提交，不称排队，无可靠评估ETA。

11:27真实008 GPU3 PID2070782 running/worker_alive=true，step14181、stop_after_step20000；GPU2:5583 PID206403仍ready。4090实测GPU0/1空余48847/49078MiB，未以卡空闲代替入口可用。细证据workflow/train008-eval-receipt-v080.json。仅更新计划/记录，未改网络或工作台代码；.git只读未提交，不改权限。本轮在明确门禁回执后结束。

## 2026-12-04 11:49 v081：几何隔离同步/CPU通过；真实输入与14k隔离门禁未通过

- geometry-sync/cpu-tests：固定GitHub main `2e112f4ca0ee9162553ac895f90aecf0705bd12a`，8文件同步至独立非运行目录 `/tmp/memory-vla-geometry-v081-hV165c`，全部Git blob核验；几何blob `2bb01dd7b4aa1433238362a9e8840b7875e52abc`。新增几何、kinematic候选/固定overlay、旧候选CPU共16 passed/2.12s。没有覆盖活动部署或共享工作区代码。
- real-contract：真实数据state float32[61]、三路pose float32[7]已读取；相机K/已验证光学外参/逐次像素变换与token映射、raw-q/FK几何provider未接通训练和推理。独立CPU处理器加载在匹配服务缓存后仍遇tokenizer触发HF model_info的OfflineModeIsEnabled，真实grid/mask/rays未实测；没有GPU模型前后向/重载验收，不用合成测试冒充通过。
- safe14k：现有sync固定覆盖5583使用的 `deployments/b1k2026_live`，参数仅enabled/once/if_changed，无隔离目标；未执行sync、未重复start，没有14k job/PID/首回合/ETA。现有12k十态已做完，其他受控干预/训练态无合法现成入口，不重复12k/Radio/8000；20k保留v080预登记，待用户发布后调度。
- receipt：008 GPU3 PID2070782仍running/worker_alive，实查14547步；远端pause.request与工作台均stop_after_step20000。GPU2:5583 PID206403 ready、12k SHA不变，无5584；launch无active eval。本轮不改网络/工作台、不启V0.1、不建Agent、不碰其他GPU/作业；.git只读未提交。

详细文件:行、真实数值/shape、测试命令和原始错误：[workflow/geometry-acceptance-v081.md](workflow/geometry-acceptance-v081.md)；结构化回执同名json。v081各节点完成核查：CPU通过，真实接入与安全14k执行为明确阻塞，不称实验运行。

## 2026-12-04 15:16 v082：新版18项CPU通过，真实捕获入口缺口

- sync/cpu/overlay：固定8f461917050085af772148479a0ce0459d91fad0，15文件逐Git blob一致，新隔离目录/tmp/memory-vla-v082-8f461917-uvc2on。新revision18 passed/2.48s、0跳过，实际/usr/bin/python3、torch2.14.1+cpu；文档原生venv执行退出1：No module named pytest。独立overlay物化10文件，上游及活动部署不变，未重跑旧revision。
- capture/assets/inputs：安装VisionSensor.intrinsic_matrix:909使用真实cameraProjection与renderProductResolution，未套旧K。现有restore API无原生obs NPZ/运行时标定导出字段，PNG记录不含proprio/K；遵守不改工作台范围，未提交无关回放/认证。真实URDF/USD hash核对完成，但assets/inputs未执行，无passing receipt、真实grid/token/rays/FK误差或编码一致性结果，不能用CPU合成测试替代。
- real-data：A100只读原008 job/data manifest hash核对；train episode8000/raw400010 frame1943在真实抓袋[1740,2146)内，state float32[61]、三pose float32[7]，训练RGB头720²/腕480²（元数据）。实际读数见结构化回执，不把训练帧当原生仿真观测。
- receipt：宿主只读systemd查询两4090空余47899/48478MiB；裸sim解释器缺依赖与注册worker bootstrap分开，不认定宿主驱动/正式worker损坏。008 GPU3 PID2070782 running/18368步/worker_alive，20k stop保持；GPU2:5583 PID206403保留。新增GPU job0，assets/inputs/model均未启动；无V0.1正式训练/部署。capture入口补齐前无可靠后续ETA，未称排队。Git只读未提交。

完整执行命令、文件:行、原始环境错误与三路未知字段：[workflow/geometry-acceptance-v082.md](workflow/geometry-acceptance-v082.md)；JSON同名。后续需云端在已有认证恢复路径补有界原生观测/标定导出；本轮没有修改生产源码或新增旁路系统。

## 2026-12-05 02:18 v088：真实inputs/model验收通过，正式入口待云端

工程rg-eng-eval/rg-eng-stage；plan-v088。云端d10986a043eac7f21d6d5cdc5dcb7153289d483e validate blob8bd8f72edc1fd42bd64b43af6f9563e5b08d0af6已核验。按实际错误持续隔离修复：Albumentations1.4.18缓存image callback绕过trace→重绑受支持image callback；原生FP32权重直接调用FlashAttention→补原Trainer一致BF16 autocast；同模型重复推理亚微量非确定差异→仅工程进程确定性执行，严格比较阈值完全不变。针对性CPU最终3 passed/0.33s，未安装环境、未改网络/动作/科研recipe或其他作业。

real-inputs a02实际exit0，A100 receipt `/nvme3/projects/memory_vla/outputs/geometry-v088-inputs-a02/receipt.json` SHA bffa9d44d2fb7e13f1ebf7e597483d3870a584ba8d1acc1ba69f547721f83749。train8000/frame1935和原生在线捕获均native encoding严格相等；三相机各grid[1,16,16]、64tokens/64有效rays，实际pixel order误差0；8个训练姿态FK最大约1.42e-6m/0.0141度。历史发布K标志仍false，运行时实测和官方重渲染profile一致不等于该历史发布批次光学校准证明。

real-model a04实际exit0/passed，receipt `/nvme3/projects/memory_vla/outputs/geometry-v088-model-a04/receipt.json` SHA f1c1095904b319b5a1d3e56336830e1718fadc66e559eff993f7ece8cae47e38。GPU3/PID3655157、快照b2d309eb243ba147f41a71eaa3f6e27bea569024d1acc4921e664b336f74ae84；原通用base digest6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d，00812k仅processor。BF16零残差最终动作/物理解码严格相等/max_abs0；两次真实梯度更新loss1.1017084/1.2076318、native梯度非零、第二步所有要求空间分支非零；全部保存参数/dtype一致、重载最终动作和物理解码严格相等/max_abs0。临时进程已退出，GPU2/3空余81120/81117MiB；只有GPU0其他用户PID2438073，未触碰0/1。A100盘129GiB余量，正式启动前须预览checkpoint磁盘预算。

02:18正式options仍model_versions={}、仅V_0_0 registered/launch_ready=false、formal_training_available=false；train/run_identity.py:10/64、identity.py:27和training/workbench.py:188–213/323仍只支持v00，未有合法V0.1入口。云端负责此处，未伪造run或以工程checkpoint启动正式训练。正式20k job/PID/首步/ETA均无；inputs/model可执行验收已完成，不重复008/模型短测空转。工程修复完整位置、原始错误、全部失败产物及交接见workflow/geometry-acceptance-v088.md/json。`.git`只读未提交，未改权限；原20k科研授权/有效batch64/4,6,12,20k保存保持。

## 2026-12-05 09:16 v089：独立V0.1正式入口完成，唯一剩余历史K科学选择

用户新增本地最小接入授权后完成隔离测试、安全部署，未改网络/动作/既有v00作业。接入CPU70passed/8skipped；复用v088真实inputs/model不重跑。实际V0.1工程job b1k2026__v0__v01__train001__preflight001 GPU2/3严格2→4恢复完成，两rank619Adam状态/游标完整恢复，LR1e-5、batch64；全部worker正常退出。临时工程权重经受保护preview/confirm归档后永久清理，其他权重未动，GPU2/3释放，磁盘约129GiB。正式20k HTTPpreview及归档后preview通过，实际正式job/PID仍无，启动门槛仅historical_K_scientific_decision_required；未伪造历史K或批准。完整状态移交独立版本 ../v01/progress.md 与 ../v01/workflow/receipt-v089.json；精确diff/report/接续指令均已保存。Git只读未提交，单Agent，不重复008/Radio/π0.5。

## 2026-12-06 v096：安全归档及严格配对基线

会话 `d2471469-9fd5-4b0c-a533-52af65e92d33`；发起4090，存储/训练A100。工程节点与正式科研节点分列，科研方案 `rg-v00-stage/rg-v00-paired-v01`；证据位于 `outputs/storage-baseline-v096/`，计划 `workflow/plan-v096.json`。

| 阶段 | 状态 | 实际证据 |
| --- | --- | --- |
| 核实盘与真实作业归属 | 已完成 | A100 `/nvme2`=`/dev/nvme2n1p1`，ext4、3.5T、本人uid1002可写；非根盘/home。真实active会话仅本工程与原科研会话，未新建Agent。GPU0/1前序进程已退出；GPU2:5585/PID2003975归v095。 |
| 完整迁移旧权重并验证恢复 | 已完成 | Train004/005的2k/4k/6k六完整checkpoint及Train001/4k共178836576858字节=166.55GiB、173文件，逐文件SHA/大小及完整恢复试拷通过后归档并清理源副本；原评估和录像保留。第七份迁移弥补原生最终另存约12GiB模型；保留约60GiB预检产物后原盘仍余129GiB，正式四checkpoint约95.25GiB另留最终模型空间。 |
| 接通严格配对基线入口 | 已完成 | 新paired_baseline.py限制冻结配方；config/workbench/worker只为显式标志开通；保留v090/v092/v094扩展与旧V0.0规则。针对性8项通过；旧规则12通过/1跳过；补充清单后归档5项通过。活动不可变快照未改。 |
| 真实配对训练保存恢复预检 | 已完成 | 合法预留Train021/preflight001，两rank第2步保存、原supervisor严格恢复后实际第4步；各rank恢复537项optimizer状态、原scheduler/RNG/采样游标，LR1e-5、batch64。第4步SHA a7ae57c5d7cbe7953cb1385befb355ed42e4e5dcb2d395561f0ae55d48e2e138。真实heldout作业20261206-024522-4abcbc71通过，原20集19集有有效阶段、95 anchors，非闭环成功率。 |
| 正式运行严格配对V0.0基线 | 启动验收已完成，科研训练进行中 | 身份b1k2026__v0__v00__train021，GPU0/1，20k、2×8×4、constant1e-5/warmup0、save4/6/12/20k，独立通用base初始化。02:52:19队列创建，supervisor2109095，torch launcher2109898、rank0/1 PID2110054/2110055；与预检相同冻结快照22893e222c246b1ed4383dbf5320133f8b0f9ac3d00c38a541e0ed90a23b6341。真实图谱绑定方案rg-v00-paired-v01/revision65。02:55:39实查54步；首步64样本、LR1e-5、grad0.354653，七模块抽样参数delta均非零。 |
| 记录迁移和真实训练进展 | 本轮回执已完成 | 最近4→53步实际77.47秒，1.581秒/步、40.48样本/秒，含分片切换，初估剩余8.76小时，未计未来保存开销；四份完整保存约95.25GiB加原生最终模型仍有余量。现有supervisor每5秒核对生命周期，训练不中止。v095原科研会话回执已complete，10/10有效、0成功、0无效，视频待人工核查；本会话未重跑评估或停服务。workflow/receipt-v096.json及outputs/storage-baseline-v096/report.md/review.diff存完整证据。Git目录只读，未提交、未改权限。 |

预检稳态第2/4步为1.370/1.446秒，46.53/44.40 samples/s，首分片解码79–90秒；正式ETA须取真实日志区间，不能用停4步却按20k预算计算的上游train_samples_per_second。

## 2026-12-06 09:29 v099：Train021 12k配对十态启动

科研/rg-v00-stage/rg-v00-paired-v01；plan-v099。09:25核对无12k/20k重复评估、无active推理/评估，Train021 GPU0/1实际14194/20000正常；GPU2/3约32/36MiB，双4090约598/42MiB、均大于32GiB空余。A100输出盘约57.5GiB余量，4090录像盘1638969851904bytes。12k完整训练状态与三分片/Adam/scheduler/双rank RNG/游标核对通过，SHA02dec2b7a4641406ed5ad67f7a5db42f14527ec8c339f7a3b123318b310e25b4，model index无geometry/kinematic/spatial参数。

正式inference preview/start返回原生V0.0、GPU2:5585、PID2788024/start_ticks1485996775，09:29:12 loading；冻结源码22893e22…与v098相同，不含kinematic runtime。原十态/seed/预算/语言/TE on RTC off/官方FOV，双4090分波双环境；尾8183/8185因原seed均42分别单环境。显式批次workflow/train021-12k-tenstate-v099.json；尚未提交项不称排队。主训练保持，.git只读未提交。

## 2026-12-06 10:18 v099：12k十态终局与释放

09:29–10:15连续完成全部六job：e5310f5ae0d7、0e58931c9f62、a9399de20689、f20545c6ae9b、c57928a401d2、b08db58f5e2a。8182/8188/8181/8186/8190/8187/8191/8192/8183/8185十不同认证物理起点各一次，10有效、0成功、10阶段超时、0 invalid。原state_ref/seed/预算/语言/TE on RTC off/官方FOV及执行源码均与V0.1同12k配对，尾两态原seed42各单环境不变。真实首请求0.172–0.696s、全部有限23维动作、backend_error0；同12k V0.1亦0/10，仅说明成功计数无优势，不推断行为因果，待用户人工视频核查。

十视频真实Range206/1024bytes、FFmpeg全片解码exit0；真实API与现有前端adapter确认显式逻辑批次v00-train021-12k-tenstate-v099为1组/10回合/10视频/complete，无浏览器验收。原文件记录全部保留。正式stop提交一次客户端60s超时后先对账，不盲重试；随后宿主确认PID2788024退出、端口connect_ex111、工作台stopped、GPU2 used32/free81120MiB，双4090约598/42MiB。GPU0/1原训练PID2110054/2110055保持running，最新16069/20000、worker_alive=true。

20k尚未完整发布、无对应评估job，未提交或声称排队；输出盘余61732384768bytes可继续原最终保存。沿既有批准同十态协议在完整发布后核对Dot/其他客户端去重接续；无现成多来源依赖队列，未另建调度器或空等长训练。客观逐回合/播放入口workflow/paired-tenstate-v099-report.md，结构化summary及receipt同v099。无网络/工作台/训练代码改动，无新训练/Agent；Git只读未提交。

