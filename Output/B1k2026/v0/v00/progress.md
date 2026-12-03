# Progress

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

