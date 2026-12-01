# 19 官方八阶段本地验收实测

状态：**PARTIAL / 四阶段独立闭环已完成**。2026-12-01 13:20，计划v013。四阶段各1轮冒烟及5轮初评全部结束，共24有效、0无效、0成功；全部为模型stage_timeout，不是基础设施运行失败。两条首观测失配的旧尝试排除。4/8认证不变，中步严格恢复、768px完整表单及连续三阶段仍未通过或阻塞，不能宣布全部验收通过。正式训练0步，不重复16号下载/visual、不使用15号旧迁移、不修改旧冻结快照；其他会话改动保留。

## 当前验收总表（13:20，闭环终态）

本表是当前状态，下方带时间的段落和旧表均是历史记录；旧表的“未提交”“未执行”不覆盖本表。

| 验收项 | 当前结果 |
| --- | --- |
| 四阶段冒烟 | eval004 / `37f2a230b455` complete、退出0；4有效、0无效，各阶段0/1，均模型stage_timeout |
| 开门、抓袋各五轮 | eval005 / `2d6edd39bc03` **complete、退出0、10/10**；两阶段seed42–46各0/5 |
| 关门、开机各五轮 | eval006 / `da7c36740382` **complete、退出0、10/10**；两阶段seed42–46各0/5 |
| 初评证据核验 | 20/20通过身份、restore两门禁、一次policy reset、三相机摘要、逐值预测/实际动作一致、完整MP4帧数及30fps时长；0基础设施无效。冒烟另4项，保留其原空RGB摘要缺口 |
| 8765初评结果与录像 | 真实Firefox逐项选择并实际播放全部20单元，currentSrc正确、readyState4、672×448；最短推进0.166079秒，无播放错误、0写请求。24份MP4全程解码通过 |
| 暂停恢复 | 已完成单元记录及录像SHA不变，原作业仅补剩余单元；未完成单元从认证快照和新策略状态重跑。**不支持中步物理/动作队列/ensemble历史严格续接** |
| 四个未认证阶段 | 定向诊断job `20261201-104720-55181692` complete；原门禁不变，派生状态仍未认证、不发布 |
| 连续三个阶段 | 认证集合不足，未执行；不跳过中间阶段、不用snapshot重载替代状态传递 |
| 自动回归 | 2026及共用相关pytest220通过/7跳过/6subtests；native阶段89通过；Node selector及adapters27通过；阶段和共用浏览器通过 |
| 完整推理表单浏览器 | **未通过**：768px表单宽172px低于200px原验收线；后续未到达的检查未验收。UI未修改，失败截图保留 |

全部为8180单场景独立阶段诊断，不能解释为跨实例泛化。baseline固定train005/step6000，SHA `7840580fb240f8a5b041b4e5c0d9b4f465c0222dfc7cc382579078225983342b`；共享服务8068/PID3433784/start_ticks1442557038，temporal_ensemble、RTC off、inference_steps4、valid_action_steps16、23维模型动作及原task语言不变。13:19原API再次核验ready及相同checkpoint；8765和A100可达，Ada离线。该服务为复用的既有共享服务，本轮未创建、归属非本轮，不擅自停止。没有修改其他会话或训练作业。

## 最终模型成绩、初态与录像

各阶段冒烟单独统计0/1，Wilson 95%区间[0,79.35%]；初评各0/5，Wilson 95%区间[0,43.45%]。同一场景五个seed只说明本场景五次尝试，不能据此宣称总体成功率为零。模型权重、输入任务语言、推理参数、动作与物理判据保持一致，无官方示教动作替代模型动作。

| 阶段 | 冒烟成功/有效 | 初评成功/有效（seed42–46） | 每轮实际步数 | 初评总步数 | 终止原因及逐步物理证据 |
| --- | --- | --- | ---: | ---: | --- |
| 开门 skill_1 | 0/1 | 0/5 | 858、858、858、858、858 | 4290 | stage_timeout；open=true为0步 |
| 抓袋 skill_3 | 0/1 | 0/5 | 926、926、926、926、926 | 4630 | stage_timeout；held=true为0步，on_bar始终true |
| 关门 skill_6 | 0/1 | 0/5 | 480、480、480、480、480 | 2400 | stage_timeout；open始终true、inside始终true |
| 开机 skill_7 | 0/1 | 0/5 | 534、534、534、534、534 | 2670 | stage_timeout；toggled_on=true为0步 |

初评13990步，冒烟2798步，共16788真实模型控制步；逐步预测与实际执行动作逐值相等。初评每阶段五轮完整初始physical_state逐字段相等，均恢复指定快照后各自policy reset，无前一单元末态或动作队列继承。具名28关节位置/速度、物体pose、AG及truth保存在原trace和下方清单，不能将该证据扩展为中步严格续接。

| 阶段 | 机器人初始世界位置(m) | 初态关键条件 |
| --- | --- | --- |
| 开门 | [6.14576483, 0.43475586, 0.00532784] | open=false，inside=false，on_bar=true |
| 抓袋 | [6.91799068, 0.17316075, 0.00530709] | open=true，held=false，on_bar=true |
| 关门 | [6.40772009, 0.43727675, 0.00533272] | open=true，inside=true，held=false |
| 开机 | [6.30564547, 0.34775087, 0.00533946] | open=false，inside=true，toggled_on=false |

[24单元完整证据清单](workflow/stage18-closed-loop-evidence.json) 保存每个unit/seed、初始机器人pose及28关节、物体/AG、恢复回执、物理truth计数、trace/MP4路径和SHA、视频metadata/URL及20段真实播放回执。清单SHA `03d5d66c0ac5354a9d571fae2881d285cb80a68dce1b41325b3a0ea6e3a3fcdb`。原日志在各eval目录的evaluator.log及progress/*.jsonl；工作台启动日志在`/nvme3/tmp/memory_vla/web_launch/2d6edd39bc03.log`、`da7c36740382.log`，冒烟续跑日志`37f2a230b455-resume1.log`。不提交大视频或更改原始成绩。

| 阶段 | 冒烟录像 | 初评录像（seed42–46） |
| --- | --- | --- |
| 开门 | [seed42](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval004&path=videos%2Fep8180-f780-f1209-r001-a02.mp4) | [42](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval005&path=videos%2Fep8180-f780-f1209-r001-a01.mp4)、[43](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval005&path=videos%2Fep8180-f780-f1209-r002-a01.mp4)、[44](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval005&path=videos%2Fep8180-f780-f1209-r003-a01.mp4)、[45](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval005&path=videos%2Fep8180-f780-f1209-r004-a01.mp4)、[46](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval005&path=videos%2Fep8180-f780-f1209-r005-a01.mp4) |
| 抓袋 | [seed42](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval004&path=videos%2Fep8180-f1377-f1840-r001-a02.mp4) | [42](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval005&path=videos%2Fep8180-f1377-f1840-r001-a01.mp4)、[43](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval005&path=videos%2Fep8180-f1377-f1840-r002-a01.mp4)、[44](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval005&path=videos%2Fep8180-f1377-f1840-r003-a01.mp4)、[45](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval005&path=videos%2Fep8180-f1377-f1840-r004-a01.mp4)、[46](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval005&path=videos%2Fep8180-f1377-f1840-r005-a01.mp4) |
| 关门 | [seed42](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval004&path=videos%2Fep8180-f2640-f2880-r001-a02.mp4) | [42](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval006&path=videos%2Fep8180-f2640-f2880-r001-a01.mp4)、[43](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval006&path=videos%2Fep8180-f2640-f2880-r002-a01.mp4)、[44](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval006&path=videos%2Fep8180-f2640-f2880-r003-a01.mp4)、[45](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval006&path=videos%2Fep8180-f2640-f2880-r004-a01.mp4)、[46](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval006&path=videos%2Fep8180-f2640-f2880-r005-a01.mp4) |
| 开机 | [seed42](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval004&path=videos%2Fep8180-f3033-f3300-r001-a02.mp4) | [42](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval006&path=videos%2Fep8180-f3033-f3300-r001-a01.mp4)、[43](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval006&path=videos%2Fep8180-f3033-f3300-r002-a01.mp4)、[44](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval006&path=videos%2Fep8180-f3033-f3300-r003-a01.mp4)、[45](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval006&path=videos%2Fep8180-f3033-f3300-r004-a01.mp4)、[46](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval006&path=videos%2Fep8180-f3033-f3300-r005-a01.mp4) |

冒烟暂停/恢复前后，首开门record canonical SHA仍为`0093035c49fbc4d57895ca4ed16bea4294f4466b56f5af4f783d86b1246b0330`，MP4仍为`f71882b13d2df6bfcf961dfcd20105668a2a7ae7a5cd94af2e336ecb23681378`。最后三单元从剩余计划恢复，未重复已封存单元；真实并发两组各独立trace/恢复/策略reset，结合既有2/4连接CPU隔离集成3项通过，未见跨作业状态污染。

两个初评分别11:03:40–13:17左右、11:18:06–13:08左右，完整恢复耗时418.91–518.84秒/单元；实际模型控制合计约4427秒，控制期间约3.16步/秒，其余时间主要是场景加载/恢复和门禁。按两组并发的11:03至13:17墙钟估算约9有效单元/小时。遵守原逐GPU互斥，每卡一个阶段环境，未绕过锁凑双环境。未采集每进程显存连续高水位或P95服务延迟，不能声称已完成GPU利用目标验收。13:19两阶段worker结束后，两卡剩余15361/29058MiB占用来自保留的其他进程，不能算本轮用量；8765 active。

四阶段seed46首末三相机图已查看并保存为`outputs/benchmarks/stage18-final-{open,grasp,close,on}.png`。画面中开门末态门仍关、抓袋末态袋仍在台面、关门末态门仍开，与物理truth一致；开机判据以toggled_on为准，不凭颜色代替状态。四图SHA依次`a480d6dd395fc0fb0184882cd37630eb151060425fc82f7fe0a0cdd032a3bcd2`、`8b46a91e982e49b0421d7778092bae183c4c57bedafd5e2fc4e9781898c6d8af`、`cebdba7fc5a76c2badbe910b6040c9d9de35818ad822a5dfc1a864ba02459321`、`4de6c1490c030c5a4e807b5b99390438081a3ab7396b7b055460ed85065c1364`。

未完成项保持明确：768px完整推理表单回归失败；中步严格物理/动作队列/推理历史续接未支持；四项未认证、无连续三阶段，所以连续阶段闭环未执行。四个未认证原因的实测表见下方11:17记录，不放宽阈值、不重复认证或发布。整体为PARTIAL，已完成的是原预算的独立阶段模型闭环及证据归档。

11:50初评媒体验收实际播放时间：eval005开门seed42 0.172215秒、抓袋seed42 0.174847秒、开门seed43 0.171953秒；eval006关门seed42 0.178073秒、开机seed42 0.173781秒，全部无播放错误。对应时长28.6/30.866992/28.6/16/17.8秒，动作步858/926/858/480/534。汇总核验读取终态job.policy_identity.external_process作为服务进程身份；runner终态不保留server_pid是既有记录格式，不是服务进程变化。

控制端server-4090 / 8765，仿真GPU0 UUID GPU-49fbbb98-a702-2adb-f148-a55b95f77252，49140MiB。启动preview free47462MiB，required16000MiB。外部VR进程1493945、A100其他进程保留。本轮开始时8765仍为旧HTTP源码；按手册使用同一BenchmarkManager.prepare/start，原worker及持久作业目录，可由8765查询。

## 历史执行与回归记录

11:33初评检查点（尚未完成）：3/20有效、0无效、0成功。eval005开门858/抓袋926，eval006关门480，均stage_timeout；三单元预测/实际动作逐值相同、restore门禁通过、三相机摘要非空。抓袋held全程false，关门open全程true。抓袋MP4 SHA `096680fb6261e94503c9c73268af14fb365c1bfea381d260222d802d7020c1fb`、trace SHA `bc3d5429bfb6b0f598412839556ab45d0adb5accf3308aadfcffa77540b22dc8`；关门MP4 SHA `fd341f0efd98ae532df97d7d5a44aebad46e886966d7024a13a4b069035995dc`、trace SHA `91885c9969cfaf418595717b524f8494b22166147e2c8ce67dc249caeee519d3`。11:27真实启动页读到两初评job均关联原checkpoint SHA和8068/PID3433784；通过生产阶段控件收集“仅开门”请求，ID/registry/hash/端点完全匹配、0写请求。一次脚本保留旧DOM节点导致未取消其他阶段而被门禁正确拒绝；重新读取每次渲染后的控件后通过，未修改生产UI或发送start。

11:20真实8765四段冒烟媒体验收：Firefox调用生产`selectRun(37f2a230b455)`后逐个选择episode1–4，实际currentSrc依次对应开门780、抓袋1377、关门2640、开机3033的原MP4，全部readyState4、672×448，duration28.6/30.866992/16/17.8秒；最后一段实际播放currentTime0.37706。读操作全程0写请求，无mock模型/媒体。eval005首个开门初评已封存858步stage_timeout，抓袋恢复中；其余初评仍未终态。

11:18第二组初评start202：job `da7c36740382` / GPU0 / eval006，PID1635100，实际启动11:18:06，日志`/nvme3/tmp/memory_vla/web_launch/da7c36740382.log`；关门/开机各5轮、seed42–46，8068同checkpoint，10单元。与GPU1 `2d6edd39bc03`互不抢占，保持单环境/每连接独立策略状态；两组均绑定backend SHA `0a6917b9dac9b17cdd134b0d9b7da26029b679e5a480c370c639fd50a2c01ddb`。20个初评单元已实际提交，成绩仍待真实封存。

11:17未认证四阶段诊断终态：`20261201-104720-55181692` complete，1752.279365秒；子报告SHA `4265fa047949f1ff0f3f14efff6d3f1db79411d1d2a4f19aad80a1228634d3f3`。`passed=true`仅表示定向测量完整执行，无新增认证；execution_verified/restore_verified仍false，catalog四项保持不变。

| 未认证阶段 | 实测原因分类 | 冻结门禁下证据 |
| --- | --- | --- |
| skill_0 前往微波炉 | 原动作轨迹与官方边界目标存在明显偏差；不是初态恢复失败 | roundtrip/stability通过。780动作完整，781姿态样本。XY最小0.67440873m（frame712，当时yaw0.23058309rad），终点XY0.81632331m/yaw0.28558173rad；XY达标0tick，yaw达标7tick，联合0tick，最长连续0 |
| skill_2 前往袋子 | 位置与朝向达标不同步；尚无依据归咎切分或放宽谓词 | roundtrip/stability通过。168动作完整，169样本；最小XY0.02202506m（frame1373，yaw0.06040043rad）；终点XY0.02988150m/yaw0.06042194rad。位置7tick、yaw34tick分别达标，联合0tick、最长连续0 |
| skill_4 携袋 | 原起点缺少真实抓持前置，且恢复后稳定性不通过 | 原候选held=false、AG为空，4tick位置漂移8.819mm超过3mm；连续原动作从1377在1821建立真实AG，到1840 held=true且前置成立。派生原生快照含右臂FixedJoint，尚未恢复认证 |
| skill_5 放袋 | 原起点同样缺少抓持；连续重建后仍有操作失败 | 原候选held=false；连续到2190时held=true且前置成立，生成含真实右臂AG的派生状态。1377→2610共1233原动作、1234样本，held在1821–2416为真（596样本），2417首次释放，此后袋子未放入；全段inside=true样本0，最终袋位置`[5.82491636,-0.21959433,0.09301281]`，held=false |

两导航谓词的实际XY/yaw误差与冻结阈值直接核对，不用FUR。来源是已审计原区间及官方边界；当前测量不能进一步区分累计动力学/控制差异与切分选择的因果，不编造根因。连续原动作仅用于上述诊断，不计GR00T成功率。

派生诊断快照保存在原诊断作业目录：`derived-skill_4.scene.json` SHA `4bcc2567e745a5227dbff6667e561ca0d2e44dc25bcee0ad275b099680fda79f`；`derived-skill_5.scene.json` SHA `cc3d84665a1e7b2dea1386c92033b040f8a999233fe691c21621983f8ac83084`。1840机器人位置`[6.90287781,0.18015954,0.00528552]`、袋位置`[7.50912333,-0.48782045,1.08306170]`；2190机器人`[6.34252453,0.61549205,0.00538234]`、袋`[6.00025988,-0.16110985,0.96295404]`。两份均保持restore_verified=false，不替换原候选、不写bundle；需要新环境恢复与余段认证才能讨论发布，当前没有这些认证证据。没有连续三个已认证阶段，连续闭环仍不执行。

11:16新增真实验证：eval005首单元`observation_refresh`在control_tick0记录三路相机（left/right/zed）恢复前后非空SHA，三路均变化；摘要修复已在真实嵌套观测中生效，发生在restored/policy_reset/model_action之前。完整值在该单元`progress/*.jsonl`。复用真实worker1618251的PYTHONPATH/LD_LIBRARY_PATH，sim Python CPU阶段unittest **89项全部通过**（0.270秒，无仿真启动）；专用阶段选择浏览器五屏宽通过、零写；共用结果/备注/训练控件浏览器三Benchmark五屏宽通过、写请求均mock。完整推理表单768px失败仍单列，未以其他浏览器通过覆盖。

11:11浏览器排错结论：仅更新`tests/inference_evaluation_browser.py`夹具，原阶段索引异步读取须等待；共享服务能力和续跑记录必须同时更新mock API，否则页面正常刷新会用旧夹具覆盖手工赋值。修复这些夹具问题后，真实生产页面通过双服务选择/预览、四环境共享服务及续跑检查，随后**仍失败**于768px布局：`eval-config` left325/right497/width172，workspace为`280px 452px`。截图`outputs/benchmarks/stage18-browser-768-failure.png`已保存并查看；实际表单被固定侧栏和配置预览挤窄，尚未满足原有最小200px验收。仅更新测试使用当前`.launch-workspace`布局，未放宽断言、未修改UI。全套推理表单浏览器回归不能报通过；其余未到达的后续检查仍未验收。此前该套所有写请求均为mock，不影响真实作业。Node selector通过、adapters27/27通过。

11:04初评派发：原`/api/launch/preview`200核对10单元、seeds `[42,42,43,43,44,44,45,45,46,46]`、GPU1和原checkpoint/bundle；原start202，真实job `2d6edd39bc03`，启动11:03:40，父PID1616206，输出`Output/B1k2026/v0/v00/train005/step006000/eval/task040/eval005`，日志`/nvme3/tmp/memory_vla/web_launch/2d6edd39bc03.log`。开门/抓袋各5轮，源码b4d8558，backend SHA `0a6917b9dac9b17cdd134b0d9b7da26029b679e5a480c370c639fd50a2c01ddb`；未修改旧eval004。此时加载中，无初评终态成绩。GPU0仍跑官方失败诊断，关门/开机组待该卡按原锁正常释放。实时其他2025仿真与推理进程、VR全部保留。

摘要修复后广回归：`python3 -m pytest -q tests/test_b1k2026*.py tests/test_workbench_shared_controls.py tests/test_task_stage_api.py --tb=short`，**220 passed、7 skipped、6 subtests passed**，76.29秒，1项torch弃用warning。

11:02最新状态：修复后四阶段冒烟eval004 / `37f2a230b455` **complete / returncode0，4有效、0无效、0成功**。开门/抓袋/关门/开机分别858/926/480/534步，均stage_timeout；这四项已通过基础设施冒烟，模型操作失败。各阶段单轮0/1，Wilson 95%区间约[0,79.3%]，样本极少，不代表跨场景性能。各五轮初评尚待提交，后续另表统计，不与单轮或两条工程弃用混算。

开机 `ep8180-f3033-f3300-r001-a02`：534次预测与实际动作逐值相同，物理open=false、inside=true、toggled_on=false全程不变。初始位置`[6.30564546585,0.34775087237,0.00533945858]`、四元数`[0.0000979621,-0.0000992413,-0.7003479004,0.7138017416]`，恢复两门禁通过。MP4 H264、672×448、30fps、534帧/17.8秒，1034274 bytes，SHA `10e3612c8a0eeb2eefc59930bfdc2eab407fee5d864b8663ccd2db022a9c2809`；trace1817591 bytes，SHA `8b4bf08cdf47275ecf1887d6dc842ba069abfd484ce4774cac14ca2cfba09578`。已查看第0/533帧，未用任务进度替代物理判据。

冒烟全部终态后，再次核对开门record SHA `0093035c49fbc4d57895ca4ed16bea4294f4466b56f5af4f783d86b1246b0330` 和MP4 SHA `f71882b13d2df6bfcf961dfcd20105668a2a7ae7a5cd94af2e336ecb23681378`，暂停恢复前后完全一致。四单元分别restore/reset，已完成单元不重采样；中步严格恢复仍未支持。

现按`workflow/plan-v013.json`接续，仅修复摘要使用官方`_preprocess_obs`的平铺结果，after直接读取实际`state.obs`。先前嵌套回归失败现转通过；backend/job/diagnostic_plan共11项通过（1.70秒）。旧eval004绑定不改写、不迁移；旧空摘要缺口保留。浏览器推理表单回归再次真实失败于“阶段索引正在读取”，写请求均拦截，无GPU提交；测试夹具待修正。

接续检查（10:56）：eval004 已封存开门、抓袋、关门三个有效模型单元，均为阶段超时；开机尚在恢复。以下旧表和历史时间线不是最新闭环成绩。各五轮初评尚未提交。

关门单元 `ep8180-f2640-f2880-r001-a02`：480步，480次预测与实际动作逐值相同，门全程open=true、inside=true、toggled_on=false，恢复roundtrip/stability均通过。初始位置`[6.40772008896,0.4372767508,0.00533272326]`，四元数`[0.00009358395,-0.00007770096,-0.6886234283,0.7251191735]`；完整28关节与物体状态保存在trace。MP4为H264、672×448、30fps、480帧/16秒，1099548 bytes，SHA `59a14b3d34544e80e7ffd3b8fc4d753fd5adec05fbb3b164c48392639431b60b`；trace SHA `959b63cf58a338642ba96aeb8af84e117f75512b3a54740284071009f5af4140`。实际查看第0/479帧，门仍打开，手臂抬起；不以FUR判定失败。

嵌套观测摘要回归已真实复现：`python3 -m pytest -q tests/test_b1k2026_stage_backend.py --tb=short` 得到1失败/4通过，失败为RGB键集合为空。实际官方`get_obs`返回嵌套dict，而原摘要只识别平铺`::rgb`键。三次纯render和首帧修复已实测生效；此处仅摘要采集缺失。等eval004终态后复用官方`_preprocess_obs`结果修复，保持在跑执行源码hash不变。

| 实际检查 | 结果 |
| --- | --- |
| 系统Python unittest discover，test_b1k2026_stage*.py（初始） | 81项，7跳过，其余通过 |
| pytest test_b1k2026_stage*.py + snapshot_requests（修复后） | 77通过，7跳过，6subtests通过 |
| 原restore worker PYTHONPATH与仿真Python，同一unittest（最终） | 83项，6跳过，其余通过 |
| node tests/test_workbench_stage_selector.cjs | 通过 |
| node --test tests/workbench_adapters.cjs | 27通过 |
| pytest test_b1k2026*.py + test_workbench_shared_controls.py + test_task_stage_api.py（最终） | 207通过，7跳过，6subtests通过；121.82秒；torch弃用警告1项 |
| python3 tests/b1k2026_stage_browser.py | Firefox八阶段索引、全选原生、未认证partial拒绝、设备/过期响应隔离、五屏宽通过；无真实写请求 |
| PYTHONPATH=.:evaluation/scripts:train python3 tests/workbench_shared_browser.py | Firefox共用结果、标注、备注、训练控件、三Benchmark、五屏宽通过；写请求均mock |

## capture：8180完整官方候选

作业 `20261201-001920-c8eb0e81`，mode=official_state_capture，episode8180/max_actions3322，GPU0，实际启动00:19:20。产物位于`outputs/benchmarks/web/20261201-001920-c8eb0e81/`，含plan.json、state.json、restore-spec.json、run.log、官方子报告及实际候选和PNG。

固定BEHAVIOR a8247a8cc1633fe1ca0cc66aa07243d46c64f155，OG3.9.3-post2 / Isaac5.1。raw demo_0 SHA a9ad4856b0756c1c81b09923657ef49d73617bc8aa9c01ec3413242aca9e5812；官方HF revision f9d2901112993d75684223820eec70722806c2c4。复用16号已完成逐字节核验，无下载。registry canonical SHA ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0。

采集complete，elapsed1675.311940830201秒，6646次官方回调。八起点及三个导航终点均存在；实际明确加载边界为0/780/1209/1377/1840/2190/2610/2640/2880/3033/3300，共33张PNG，三路相机完整。没有把最终state[3322]声明为官方显式加载。3300真值为open=false、inside=true、toggled_on=true、held=false。

每份候选均244对象、28机器人关节、6组控制器、AG空、popcorn270粒子。全部候选SHA已逐文件核验，restore_verified仍false。

| 候选 | before-action帧 | SHA256 |
| --- | ---: | --- |
| skill_0 | 0 | 2f11f2a7781e3b0841af81caae15c69f43e673cdec9ddfd57e960a992cf944cd |
| skill_1 | 780 | 46d9a90c2cbc672cc03bfdb517e7ff392cf1019cd8cff43a604d3b98c424a5fa |
| skill_2 | 1209 | e4f87a59fb5dee49e522b85af6b55de1715d717c245fc9ed9b086196dc644924 |
| skill_3 | 1377 | 52e021b77760486d95256c224021a0cda212a8d57b8ca9a9a3aacb6bac54c822 |
| skill_4 | 1840 | 3b1c6b81bd70b886460c8da9c08eef8406fcc5ff4e9644d46f1bc3140db61d88 |
| skill_5 | 2190 | 289f843e63372cc532b465c6f3af582d0d10fba5f494d734259473a96a682bc4 |
| skill_6 | 2640 | 5168f5928cffc6abe1767c06f135a0229601848b1405f1460c34f1acf7b3a661 |
| skill_7 | 3033 | 91526346d54a1922bc8c31c36acd32a1fd159543c1b7494c40ba41e68f5de6d9 |

官方子报告SHA `397ccdbb4e8f574a83cec5a01b496197ccb34057df3e34869c7481275159d711`，restore-spec SHA `ef647dfde2203869956a8f9eda21f5e23eb1842155ec28e7262bbb4b1fe52450`。已实际查看780/1840头部相机、3033三相机。末段耗时较长；不猜测其内部瓶颈。退出前Kit property窗口异步回调报NoneType.scroll_y_max，原日志保留；native_returncode=0且全部采集证据完整，此为退出期界面错误，不据此推断物理认证通过。

### capture期间发现的抓取证据限制

1840帧袋子已离开台面，图像中靠近右夹爪，但官方回放的candidate-specific `is_grasping` 为FALSE(-1)，左右均如此，保存的`ag_obj_constraint_params={}`。不能以图像邻近替代真实抓取约束。

按systematic-debugging追查固定上游`OmniGibson/omnigibson/robots/robot.py`：deserialize在1183行建立空AG字典，只从1187行的`_AG_MAGIC`尾块载入约束；1957行起的assisted抓取真值读取真实`_ag_obj_in_hand`。该raw的3323×4951 state数组中，官方sentinel `float32(1e8+123456)`出现0次。旧记录缺少这类序列化约束，官方加载后为空，符合源码行为。未开发自研迁移或人工补抓取关节；后续依赖held前置条件的阶段必须继续按实测门禁判断。

## calibrate：重复恢复测量

两项独立作业已通过原manager预览并启动，均绑定上述完整capture，seed42、propagation_steps1、roundtrip_atol=stability_atol=1e-4、导航参考0.1m/rad、hold_steps1。这些是测量配置，不签发认证。

- GPU0：`20261201-004808-fb5dada2`，preview free47460MiB。
- GPU1：`20261201-004809-d566cafd`，preview free42305MiB；保留该卡外部VR进程。

两个job均complete，分别1143.41/1150.02秒。八候选重复测量结果逐值一致，两份子报告SHA均`66c7ae7b855368ad7204d024774b283c1ebc762cbd73f1b6f4f8670c2a2522d9`。8/8有测量、8/8在1e-4参考门禁未通过；外层passed仅表示测量完成，没有任何认证。

首四候选重复测量的世界位置误差均1.430511474609375e-6米、quaternion分量误差1.1920928955078125e-7、机器人关节读回误差0。physics-only单tick最大关节漂移0.0012624247901840135，物理真值保持。全部有popcorn位置数值差异；从skill_1开始另有particle_counter离散差异，当前1e-4参考门禁均未通过。原始失败保留，不以calibration外层passed代表认证。

按固定上游源码定位：MacroParticleSystem._load_state按当前原生粒子ID重算counter，env.reset加载初始粒子数量并未复位分配器；下一次scene.restore新建粒子使用后续ID。raw scene_file实读n_particles=particle_counter=263，而八候选均270；不能将这个初始集合误记为空。已增加最小适配，在原生scene.restore前调用现有system.reset()；不改快照、不手写粒子编号、不修改固定上游。另为原compare_state补充实际差异值和最大浮点误差，门禁逻辑不变。两项新回归先复现失败，再修复通过；阶段pytest77通过/7跳过/6subtests，广回归207通过/7跳过/6subtests（69.31秒）。原校准进程已载入旧模块，仍完成原始测量；修复效果须由新作业实测，不把单测当物理通过。

原报告的skill_4/6/7还有即时on_bar与capture不一致；这些关系值不在原生快照持久字段中。固定上游Simulator.load_state明确说明OnTop/Inside等空间关系在物理步前可能不准确；TensorizedRelativeState._get_value读取CPU mirror，step_physics刷新该mirror，但先前get_value的对象级cache仍须丢弃。现保留即时truth与deferred_truth_fields证据，roundtrip仍严格校验持久字段、pose、open/toggle/held/grasp；physics-only传播后调用原生obj.clear_states_cache，再将全部六项truth严格与capture对齐。没有忽略传播后真值不一致或伪造抓持。该场景的正反回归先失败、再通过，源码提交c395f09；粒子生命周期及差异测量提交b1774ff。

修复后两次独立实测：`20261201-011103-1846801a`（GPU0，preview free42983MiB）、`20261201-011104-545cee94`（GPU1，free42305MiB），8765确认running。源c395f09，仍复用同一capture。改用4个原生120Hz物理tick，覆盖完整30Hz控制周期；其余仍为1e-4测量参考，不签发认证。待真实数值与全部离散读回核验后冻结认证参数。

源c395f09的最终广回归207通过/7跳过/6subtests通过（121.82秒，torch弃用警告1项），原restore worker包路径及仿真Python的阶段unittest83项/6跳过通过。新回归严格覆盖传播后真值错误仍拒绝、数值容差不吞掉离散ID差异。另实际查看1377/2640/2880头部PNG：袋在台面、袋在打开的微波炉内、门关闭分别与capture一致。01:12核对到其他会话的train002/train004 step6000公开测试评估各两环境启动，原进程和录像保留，没有停止或接管。

01:22两份新测量均得到skill_0，结果逐值相同：离散字段与controller/AG均无差异，778项超1e-4的差异全部为popcorn位置；最大分量误差0.0016506314277648926米。4tick后世界位置最大漂移0.0003315061330795288米、quaternion分量0.0007795169949531555、关节0.0015563851047772914；全部六项truth与capture一致。其余候选仍在原生粒子重建中，尚不冻结参数。

粒子位置的只读诊断：从原候选朝向将239个三分量均超参考阈值的误差向量逆旋转回局部坐标，均值为[-0.0004985532059353201,-0.000058575392562727775,0.0015729685757198675]米，三个分量标准差分别7.73e-8/8.15e-8/7.69e-8米，向量长度范围0.00165088748–0.00165134251米。固定上游macro_particle_system.py:1302的getter添加旋转后的_particle_offset，而1325的setter仅在位置或朝向之一为None时减去offset，快照同时提供两者时重复计入球心偏移。此为确定性的原生读回限制；没有改快照、补坐标或改上游。最终容差须结合八候选完整重复测量，仍严格核对所有离散字段和物理真值。

01:25实时8765确认其他会话train005/train007正在训练，train002/train004 step6000各双环境评估运行，A1008062/8064为其策略服务；保留全部作业。两4090实测已用37476/41260MiB，本轮不再新增仿真作业。后续部署须先隔离验证原Handler并重新核对活动状态，不能直接重启8765。

部署准备的真实隔离核验：原workbench.api.server.Handler临时本机端口34283读取真实registry，八阶段options返回200、stage_routes.eval=false、certified_stage_ids=[]；真实单阶段POST preview返回400「stage execution not verified for this task/device」。生产stage_selector.js返回200，SHA b78fa6d0c118d02f4cc2425bc61bb7735f79d6a17c9e07ddf94fd918f626879e；另试探的benchmark_workbench.js不是现有资源，返回404，未据此修改或另建资源。日志`outputs/benchmarks/stage18-isolated-http-20261201.log`。未调用start，未持久启动第二工作台。

原restore_evaluation_jobs从真实记录恢复查询，实际running评估aa3048f2f69f/PID1298079/start340698030、9b74a2809c8f/PID1295452/start340689320均保持相同输出和running；日志`outputs/benchmarks/stage18-detached-jobs-20261201.log`。原systemd服务MainPID1060062、KillMode=process，此时仍未重启；这些准备核验不等于已完成8765部署。

### 完整双重复结果及冻结参数

修复后两作业均complete，耗时3256.291211/3312.711884秒；8/8结果逐值一致，完整子报告SHA均为`30f0d5cd2c070c86abe7896c21d0658b2ea821ffb5978d73a13a09545289ebf8`。全部六项传播后truth均与capture一致；超1e-4的state_fields差异全部为粒子位置标量，无其他字段差异。两次恢复不是八阶段动作认证。

| 候选 | 粒子最大分量读回误差(m) | 4tick最大位置漂移(m) | 最大quaternion分量漂移 | 最大关节漂移(rad) |
| --- | ---: | ---: | ---: | ---: |
| skill_0 | 0.001650631428 | 0.000331506133 | 0.000779516995 | 0.001556385105 |
| skill_1 | 0.001647591591 | 0.000332683325 | 0.000972079717 | 0.002006528361 |
| skill_2 | 0.001646041870 | 0.000330567360 | 0.000963941755 | 0.001988925229 |
| skill_3 | 0.001646041870 | 0.002433776855 | 0.000771955216 | 0.002590179443 |
| skill_4 | 0.001647949219 | 0.008819103241 | 0.002518281341 | 0.008239030838 |
| skill_5 | 0.001650013030 | 0.001615524292 | 0.001588992774 | 0.002117128577 |
| skill_6 | 0.001641392708 | 0.000335738063 | 0.000977419564 | 0.002025011607 |
| skill_7 | 0.001639842987 | 0.000345960259 | 0.001003158162 | 0.002075012613 |

按用户本轮授权，在首个认证前冻结：seed=42，propagation_steps=4，roundtrip_atol=0.002，stability_atol=0.003，position_tolerance_m=0.03，yaw_tolerance_rad=0.03，hold_steps=3。原manager请求及restore-spec继续绑定实际值。

依据：2毫米读回阈值覆盖重复测到的官方球心偏移，仍精确比较全部离散状态。3e-3传播阈值覆盖除skill_4外的最大实测漂移0.00259018，保留约16%余量；skill_4的8.82毫米漂移仍拒绝，不为该候选放宽阈值。其AG为空且held=false，携袋前置也不成立，须保留这两项真实失败。

导航目标直接来自官方780/1377/2190边界；各起点距目标2.7380/0.50374/0.66138米，yaw差2.29326/0.67124/0.94076弧度。3厘米/0.03弧度为诊断位置与朝向门槛，显著高于已测恢复/单控制周期扰动界、明显小于最短导航位移，并不声称是从多场景统计得到的公差。连续3个30Hz实际动作读到目标为真才成功，目标保持0.1秒；传播测量4个120Hz tick为一个完整控制周期。后续实际动作若未达标即失败，不将阈值随失败扩大。

### certify：实际作业

作业`20261201-020825-0ea0060c`，GPU0，原manager preview free20827MiB/required16000MiB后同配置start；使用以上冻结参数、完整capture及3322动作预算。八阶段逐一进行前置条件、初始目标未满足、严格恢复、传播及真实原动作保持判定。启动代码HEAD d67490e，物理执行源码内容沿用已回归版本。最终complete，3306.6651295633055秒，native_returncodes.official_stage_certification=0。外层passed表示产出可发布子集，不表示8/8通过。

| 候选（0起算） | 技能 | 读回 | 稳定性 | 前置成立 | 初始目标未满足 | 实际原动作数 | 持续目标成功 / 认证 |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| skill_0 | 前往微波炉 | 是 | 是 | 是 | 是 | 780 | 否 |
| skill_1 | 开门 | 是 | 是 | 是 | 是 | 229 | 是 |
| skill_2 | 前往袋子 | 是 | 是 | 是 | 是 | 168 | 否 |
| skill_3 | 抓袋 | 是 | 是 | 是 | 是 | 446 | 是 |
| skill_4 | 携袋前往微波炉 | 是 | 否 | 否 | 是 | 0 | 否 |
| skill_5 | 放袋 | 是 | 是 | 否 | 是 | 0 | 否 |
| skill_6 | 关门 | 是 | 是 | 是 | 是 | 186 | 是 |
| skill_7 | 开机 | 是 | 是 | 是 | 是 | 168 | 是 |

导航两项在完整标注动作区间内未满足冻结的持续目标门槛；本轮没有逐步导航误差轨迹，不能进一步把失败归因为某个确定误差源。skill_4的8.82毫米漂移及held=false均真实拒绝；skill_5因held=false拒绝。skill_3从1377起点执行真实动作后动态建立抓取约束并通过，不代表1840/2190快照携带了该约束。没有修改原数据、补造AG、增加失败阶段容差或发布失败项。

认证产物均位于`outputs/benchmarks/web/20261201-020825-0ea0060c/`，03:13再次逐文件核对：

| 文件 | SHA256 |
| --- | --- |
| stage_bundle.json | bfe42804d5228e18d7eb3c6097d133cac3bab2c95b290d7da3f444f1eac10db8 |
| restore.json | b289e8c4c83303bb64aa203bcc010e1d9db24b0875dcde9557a7c8a352c1b60e |
| restore.official_stage_certification.json | 059d71983f54054c6a9ac95f9253935418e152275b0d3d08b0c8a13971aa9491 |
| restore-spec.json | e90542fad2a7cd6ae6bfad0512ead24c1594fc279591f50769eb1f2016fc21bb |

## publish：四项认证发布与8765安全部署

原`stage_bundle --job 20261201-020825-0ea0060c`校验complete、物理/执行源码、raw与快照摘要通过，再使用同命令`--write`发布。指针为`outputs/b1k2026_stage_registry/task040.native.json`，source_episode_id=8180，scene_protocol=task040-official-playback-native-v1，legacy_equivalence_verified=false。发布集合严格为：

- `task040_8f4e844fcf43`：开门。
- `task040_1967bff4ce71`：抓袋。
- `task040_ffd654eaff30`：关门。
- `task040_b57d225aa65a`：开机。

先使用原Handler临时端口46239核验发布后真实catalog，随即关闭隔离服务。原HTTP systemd服务KillMode=process，原restore_evaluation_jobs核对真实在跑记录后，于约03:05仅重启`memory-vla-web-8765.service`；MainPID从1060062变为1354482、ActiveState=active。证据`outputs/benchmarks/stage18-safe-deploy-20261201.log`。

部署前后评估`aa3048f2f69f`/PID1298079/start340698030、`9b74a2809c8f`/PID1295452/start340689320及其输出保持不变，状态均running。A100 train005/PID2313015、train007/PID2345591同样保持running。没有重启worker、修改旧快照、暂停其他任务或新增训练。

8765真实GET options返回200、stage_routes.eval=true、以上四项certified_stage_ids，source8180；stage_capabilities.eval=false仍表示未认证旧等价恢复协议，不覆盖已验收的官方快照诊断路由。全八项标签保留可读，部分执行只允许已认证集合。

## diagnostic：真实模型身份与当前资源阻塞

锁定复用中的N1.7自训练V_0_0，Task40 train004/step006000，checkpoint为`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004/step006000/checkpoint`，SHA256 `ed69357de184a66d20994123843248c02987e0a07e51423e1682bde09aba95d2`。A100原服务172.28.62.17:8064，PID2310512/start_ticks1439801896，connection-v1独立会话；该服务属于其他运行任务，本轮未创建或停止。真实API状态在ready/loading间变化，不能把既往ready当作永久可用。

语言严格为该checkpoint的task_description：In the kitchen, take the popcorn bag from the countertop, put it into the microwave, and heat it until the popcorn is cooked so the cooked popcorn ends up inside the bag.

开门请求保存在[workflow/stage18-open-door-request.json](workflow/stage18-open-door-request.json)。真实8765 preview通过：diagnostic-stage-v1、8180、一个独立单元、seed42、动作预算858、hold_steps3、录像开启30fps、绑定以上checkpoint SHA与认证bundle SHA。预览拟分配train004/step006000/eval/task040/eval002；预览产生的空目录没有job.json或worker，不算实际job。

同配置start返回HTTP400：`该 GPU 已有工作台评估，请选择另一张 GPU 或等待结束`。核对jobs无本轮eval002记录。GPU0/1分别仍被上述其他会话双环境评估占用；03:09实测已用27660/32305MiB，虽然余量20827/16204MiB，原LaunchManager.start对非旧collect任务执行整卡互斥，不能绕过。

源码核对：wait_for_gpu虽在原生请求允许字段内，当前未实现GPU等待；原EvaluationPipeline也会将该资源拒绝标记failed，没有等待该卡释放的原生队列。因此本轮是**待提交**，不是queued。没有新建私人调度器、改变任务kind或放宽整卡锁。待原卡释放、确切服务重新ready后，须重新走同配置preview/start并核对真实job；若复用服务已由所属任务释放，应通过原推理preview/start恢复确切权重，而非借用8062不同模型。

### 发布后线上门禁实测

03:11日志`outputs/benchmarks/stage18-live-gates-20261201.log`：四个失败阶段逐一POST preview均400，错误明确为selected stage lacks physical certification；选择连续skill_1/2/3同样400。开门单项与开门+关门独立两项预览均200，stage_plan分别1/2单元。上述只有preview，无新start。

该批最后一次全选预览因8064瞬时未ready返回400，检查脚本因此未全绿，原始Traceback保留。随后同配置单独复核，`outputs/benchmarks/stage18-live-full-route-20261201.log`记录全选HTTP200、stage_plan为空、原生human_demo_mean超时协议，仍精确绑定train004 checkpoint SHA；不是回落部分阶段或修改模型身份。

03:17保存同配置再次preview→start的真实日志`outputs/benchmarks/stage18-open-door-submit-20261201.log`：预览200且完整记录858动作单元、原任务prompt、快照引用及bundle/checkpoint SHA；start400为同一GPU互斥错误，随后jobs核对eval002_actual_jobs=[]。当时其他会话aa3048f2f69f使用GPU1、9b74a2809c8f使用GPU0，PID/start均未改变。

03:19真实Firefox页面验收通过，日志`outputs/benchmarks/stage18-live-browser-pass-20261201.log`：等待原页面真实options及8064身份加载后，通过生产evaluationStages选择已认证开门、非连续开门+关门独立执行、显式选择连续关门+开机；四个失败阶段和连续1/2/3均提示缺少物理认证，全选连续返回null以保留原生路线。整个浏览器验收零POST、零GPU提交，没有mock服务或模型结果。该项只验收线上选择交互，不算真实两阶段物理执行。

此前浏览器探针的失败日志也保留：初始就绪条件返回组件对象、经JSON序列化为{}被Python当作未就绪；随后过早选择尚未加载的服务、以及误以为清空后选择相邻阶段会自动从independent改回continuous，分别导致探针断言失败。最终按真实加载状态和显式执行方式核验通过；未为测试修改生产UI。逐步恢复、结果页真实诊断视频及暂停续跑仍须实际模型作业支持。

## 03:19历史验收状态（当前结果见顶部）

| 关卡 | 实际状态 | 尚缺证据 |
| --- | --- | --- |
| 八阶段候选与双重复测量 | 已完成 | 无 |
| 逐阶段物理认证 | 已完成，4/8通过 | 失败四项保持关闭，不能宣布八项均可执行 |
| 四项发布、HTTP安全部署、API及线上浏览器选择门禁 | 已完成 | 与真实闭环运行验收分开 |
| GR00T开门单阶段 | 资源阻塞，未提交 | 真实job、模型动作、物理结果、有效分母、MP4与artifact读取 |
| 非连续两阶段独立恢复、暂停后仅续跑剩余单元 | 未执行 | 前置真实单阶段完成及资源可用；不能用CPU回归替代 |
| 连续三阶段无reset及衔接 | 认证阻塞，未执行 | 通过集合中不存在连续三项；关门→开机仅两项，不能冒充三项 |
| 模型阶段成功率、任务Q-score | 未产生 | 本轮没有模型闭环有效回合；4/8是认证候选比例，不能当模型成功率 |

原生run.log、worker.log、物理报告、完整scene JSON、33张原始边界PNG及认证bundle保留在实际作业目录。没有为尚未启动的真实闭环编造视频、暂停/恢复记录或成功率；16号开门smoke不替代本轮GR00T模型评估。本轮适用范围仅8180单示教单环境诊断，不宣布20场景泛化或官方public-test完成。

## 18号补充：四阶段真实GR00T闭环（v012历史执行记录）

最新修正（10:00）：首批两条raw记录虽标valid=true且正常退出，但存在首观测视觉/物理失配，验收审计排除，不作为模型成功率的有效分母。修复后作业37f2a230b455正在运行，尚无可报告的修复后成绩。以下v010首批日志保留作为问题证据。

本节更新上午的实际执行，前节“未提交”是03:19时的历史状态。GPU1已可通过原LaunchManager整卡互斥；GPU0完整任务作业`77823d6fe972`继续运行，未停止或抢占。A100 GPU0现有推理服务`172.28.62.17:8068`、PID3433784/start_ticks1442557038复用，不新增服务、不重启8765。A100 GPU1/2虽空闲，当前评估设备能力只支持local/Ada；Ada实时离线，未绕过设备能力与锁。

实时baseline为V0_0 `b1k2026__v0__v00__train005__step006000`，checkpoint SHA256 `7840580fb240f8a5b041b4e5c0d9b4f465c0222dfc7cc382579078225983342b`；v010纠正了v009中遗留的train004身份，后续统一此权重。原任务语言、temporal_ensemble、RTC off、inference_steps4、valid_action_steps16、23维动作保持。阶段bundle、物理判据及hold_steps3不变。源码4a3eb32只增加阶段实测证据，未修改物理认证源码、官方资源、模型网络或训练策略。

预算为四阶段各1轮冒烟+5轮初评。每个单元从该阶段认证快照独立恢复，seed按冻结计划递增；这是单一8180场景的诊断，不是跨实例泛化成绩。模型`stage_timeout`算有效失败，恢复/传输/环境错误标记INVALID并移出成功率分母。成功判据使用具名物理状态，不用任务Q/FUR代替。

| 阶段/批次 | job / 目录 | 成功/有效 | 控制步数 | 终止原因/基础设施 |
| --- | --- | --- | --- | --- |
| 开门旧冒烟 | e041099486c7 / train005/step006000/eval/task040/eval002 | 排除（raw为0/1） | 858 | 首观测失配；原stage_timeout/complete/returncode0保留 |
| 抓袋旧冒烟 | c76ce70ed9fe / 同checkpoint eval003 | 排除（raw为0/1） | 926 | 首观测失配；原stage_timeout保留；作业paused |
| 关门/开机旧计划 | c76ce70ed9fe / 同checkpoint eval003 | 未执行 | 0 | 关门restore后收到暂停，未reset/infer；剩2单元 |
| 修复后四阶段冒烟 | 37f2a230b455 / 同checkpoint eval004 | 运行中 | 尚未终态 | attempt2，preview200/start202，GPU1 |
| 四阶段各5轮初评 | 尚未提交 | 尚无成绩 | — | 对应阶段冒烟基础设施正常后执行 |

开门冒烟`stage_diagnostics.json`记录valid=true、sequence_success=false、0 invalid。快照为`native-state:46d9a90c2cbc672cc03bfdb517e7ff392cf1019cd8cff43a604d3b98c424a5fa`，初态绑定原认证状态。首轮使用原代码，没有逐步机器人日志，不能回填；后续作业复用`progress/*.jsonl`入口记录原生恢复回执、真实初态/逐步物理状态、policy reset、模型预测动作与实际控制动作。不是官方示教动作回放。

开门录像：[8765实际MP4](http://127.0.0.1:8765/api/launch/artifact?run=Output%2FB1k2026%2Fv0%2Fv00%2Ftrain005%2Fstep006000%2Feval%2Ftask040%2Feval002&path=videos%2Fep8180-f780-f1209-r001-a01.mp4)。`ffprobe`：H264、672×448、30fps、858帧、28.6秒，与858控制步一致。已查看0/428/857帧，门未在这些采样画面打开；最终成功判定以实际逐步物理谓词为准。真实Firefox结果页正确展示“0成功/1有效/0无效”和阶段能力分析，checkpoint/8068/858步/录像关联正确；video readyState4、672×448、duration28.6，实际play成功并推进至1.977951秒。整个结果浏览验收零POST，不修改用户备注。

### 生命周期和隔离

官方wrapper与真实WebSocket codec的CPU集成测试`tests/b1k2026_sessions_check.py`在原N1.7 Python运行3项通过：两/四连接的交错预测逐值等同独立wrapper，某连接reset不影响其他连接，断线销毁本连接动作历史，容量拒绝及单连接异常不污染其他连接。测试中deliberate broken observation的Traceback是预期的故障注入，退出0，不是真实模型服务错误。未向正在运行的模型服务发送合成观测。

真实暂停/恢复待在已授权预算内执行。当前原生实现保存已完成单元，恢复只运行剩余单元；未完成单元从认证快照重新开始并reset策略，旧未完成录像归档到`interrupted/`。它不保存中步物理状态、动作队列或temporal ensemble历史，不能声称是中步严格恢复。新增两单元暂停恢复回归核对首单元逐字保留、第二单元仅执行一次、全新backend restore/reset，无动作队列继承。

### 未认证四阶段原因复核

| 阶段 | 已确定的失败类别 | 尚不能断言 |
| --- | --- | --- |
| skill_0 导航到微波炉 | 原生读回、4tick稳定性、前置均通过，780个原动作未满足冻结的XY/yaw联合3tick目标 | 缺逐步导航误差；不能把累计动力学、切分位置或目标判据中的某一项定为根因 |
| skill_2 导航到袋子 | 原生读回、稳定性、前置均通过，168个原动作未满足同一冻结目标 | 同上；不是已经证明的恢复失败 |
| skill_4 携袋导航 | 初始快照held=false，不满足携袋前置；4tick最大位置漂移0.008819103241m，超过0.003m稳定门槛 | 动态候选漂移不等于所有字段恢复错误；没有执行余段，不报模型/原动作任务失败 |
| skill_5 放袋 | 读回及稳定性通过，但held=false，放袋前置失败 | 不能用邻近、图像、FALSE枚举truthy或手工AG补成抓取成功 |

官方旧raw缺`_AG_MAGIC`序列化尾块，恢复后的AG为空；这是官方资源不携带抓取约束的已知限制。skill_3动态抓取成功不证明1840/2190两个起点含有可恢复约束。原候选、bundle和四项门禁不修改，不放宽阈值。现有`official_stage_failure_trace`只测量、不认证；本节尚无该模式的真实job，不能将新增诊断源码当作根因已测量。通过集合没有连续三项，不启动跨未认证阶段的连续验证，也不以逐阶段重新加载快照冒充连续状态传递。

本轮回归：阶段+snapshot pytest80通过/7跳过/6subtests；failure_trace unittest2通过；额外相关pytest8通过；Node selector通过、adapters27通过；官方wrapper CPU隔离3通过；新增两单元暂停恢复与backend证据回归7通过。最终广回归`test_b1k2026*.py + test_workbench_shared_controls.py + test_task_stage_api.py`为217通过/7跳过/6subtests，73.39秒，1项torch弃用warning。

额外仿真Python检查第一次命令只设置仓库/OmniGibson的PYTHONPATH，遗漏原worker的依赖路径，出现numpy/torch缺失，87项中4错误/15跳过。这是测试命令环境错误，未安装依赖或修改环境。按systematic-debugging核对runner和真实worker环境，使用其原PYTHONPATH/LD_LIBRARY_PATH后，87项全部通过、0跳过；numpy/torch来自原worker已使用的b1k2025-policy site-packages，并非切换仿真资源或协议。完整验收仍在运行，尚未宣布四阶段初评或真实暂停恢复完成。

### 首观测失配定位及修复（917a576）

抓袋MP4第0帧是恢复前的微波炉视角，第1帧才切到袋子/灶台，对照原官方capture的`frame001377-robot_r1-robot_r1-zed_link-Camera-0-rgb.png`可辨认。初始物理记录却已经是1377快照：base位置`[6.917990684509277,0.17316074669361115,0.005307093262672424]`、28关节、open=true/on_bar=true/held=false，原生roundtrip/stability均passed。926步中held真值0次，预测与实际动作逐步926/926完全相同、reset1次；因此动作来源确实是模型，但首输入图像不符合恢复物理状态，不能将这次超时完全归因于模型。

根因链：Simulator.restore只恢复场景、probe_restore只做physics-only传播；Environment.get_obs直接调用VisionSensor annotator.get_data，不触发render；原adapter在此直接预处理并infer。先增加带延迟视觉缓冲的回归，旧实现明确失败camera0!=1。复用原BatchedEvaluator视觉刷新方式，adapter现在先执行3次`og.sim.render()`再读观测，并记录三路RGB的刷新前后SHA。Simulator.render只调用render，不执行step；认证物理源码、快照、阈值、seed和动作预算未改变。修复后backend4项通过，阶段+snapshot82通过/7跳过/6subtests；GPU真验证仍以eval004实测为准。

旧作业c76ce70ed9fe的pause202已安全落到paused，原抓袋记录SHA `8ee6565f5c1e59a33d19932fe8e46f5b55508110b97b7b4a8b5c93fe28e395dd`、MP4 SHA `9c24e968989bd8ead1a1ea921f7c73d5f358c5d1d37d31167542de0ac8e00902`、trace SHA `ab7382d3dc9a4ae96a7f95b17bf914593a2ce395ff047df4cf38acf254fa55f4`保存。关门单元完成restore/stability，未执行模型控制，unit_stop paused=true/control_tick0；开机未执行。未对这个旧源码绑定计划做执行源码迁移。修复后eval004四阶段冒烟于10:00:53启动，job37f2a230b455，attempt2、seed42，各阶段858/926/480/534步预算；完成首单元后在该新计划中验收真正resume。旧2次工程弃用另记，不扩充24个有效模型单元预算。

10:12接续检查：8765在线；GPU0原作业77823d6fe972保持running，已有6个原生回合；GPU1作业37f2a230b455仍在首个单元恢复中（只有unit_start，尚无restored/模型动作），不能把启动计为冒烟通过。共享8068服务保留，Ada离线不使用。

发现阶段备注GET/POST返回400：前端已用`native:<unit_id>`稳定标识阶段单元，公共`workbench/artifacts/episodes.py`却只枚举完整任务`native_metrics`，导致已结束阶段无可匹配目标。先用临时HTTP回归复现400，再复用管理器已经验证的`stage_records`，映射unit_id、video_ref和source_episode_id；不读取未结束单元、不修改成绩或UI。回归覆盖备注保存、终态记录排序变化后身份与录像仍一致。此修复尚待8765安全重载及真实旧作业备注验证。

本轮实际回归：广回归`tests/test_b1k2026*.py`、shared_controls及task_stage_api共218 passed、7 skipped、6 subtests passed（72.37秒，一项torch弃用warning）；新增备注后shared_controls与episode_notes共22 passed（3.44秒）。复用当前真实worker1551148的PYTHONPATH/LD_LIBRARY_PATH运行sim Python阶段unittest，88项全部通过（0.249秒）；没有安装或更换依赖。Node阶段选择器通过、adapters 27/27通过。

### v012首单元及工作台实测（10:19，仍在验收中）

修复后开门单元`ep8180-f780-f1209-r001-a02`：有效0/1、858步`stage_timeout`；858次模型预测与858次实际23维动作逐值一致，所有858步物理`open=false`，未出现抓持/开机。这是模型操作失败，恢复roundtrip/stability均通过；初态机器人位置`[6.1457648277,0.4347558618,0.0053278357]`，四元数`[0.0000872565,-0.0000654791,-0.7064079642,0.7078048587]`，完整28关节及物体状态在trace中。不能用FUR或任务进度替代此阶段物理判据。

原生恢复后确实执行3次纯render，但RGB摘要为空：`get_obs`返回嵌套观测，而摘要函数只匹配平铺键。此项是证据采集缺口，不能称三相机摘要核验通过。已人工查看新MP4第0/428/857帧及官方780边界head PNG；首帧为恢复后的微波炉视角，末帧门仍关闭。当前不改变该冻结作业的执行源码；剩余单元恢复验收后再修正嵌套摘要，后续初评记录实际摘要。

暂停前封存摘要：terminal record（排序紧凑JSON）`0093035c49fbc4d57895ca4ed16bea4294f4466b56f5af4f783d86b1246b0330`；MP4（1730035 bytes）`f71882b13d2df6bfcf961dfcd20105668a2a7ae7a5cd94af2e336ecb23681378`；trace（2900155 bytes）`2c9251f05934234e64932d2b96c24aa3b15ce03d707bf85341933b94098b81f7`。pause返回202，抓袋单元正在原生恢复中，需等待安全退出后才能resume；未执行完的单元不计有效成绩。

仅重载8765 HTTP服务，MainPID1354482→1566672、ActiveState=active。重载前用原`restore_evaluation_jobs`只读确认恢复识别，重载后37f2a230b455/PID1550661/start343880149和77823d6fe972/PID1502359/start343446350身份、输出不变，未停模型服务或仿真worker。实际旧作业备注GET200，原备注为空后添加工程排除说明；原始分数/日志/录像不改。提交a01dc37。

真实Firefox在8765选择eval004已结束第1单元，核对checkpoint SHA、8068、858步和MP4关联；H264/672×448/30fps/858帧/28.6秒，HTML video readyState4、play成功且currentTime到0.578913秒，零写请求。运行中默认选择实时回合，需要点已结束回合看封存录像；首次只选运行未选回合的检查超时，不是视频生成或播放失败。

共用浏览器`workbench_shared_browser.py`通过（3 Benchmark、5屏宽、所有写请求mock）。`inference_evaluation_browser.py`旧夹具测试未通过：先遇同步收集请求早于阶段索引异步完成；隔离夹具后又确认异步服务刷新覆盖了旧夹具的共享能力字段。未为此修改生产UI或服务能力，也未保留尝试性夹具修改；其失败不能写成通过。实际eval004选择/关联/播放另有上述真实浏览器证据。

10:23真实续跑：pause安全终态后，经原`/api/launch/preview`返回200，冻结plan与checkpoint/源码不变，resume_history明确remaining_units=3；原`/start`返回202，同job37f2a230b455、同eval004输出，父PID1575290，日志`/nvme3/tmp/memory_vla/web_launch/37f2a230b455-resume1.log`，启动10:23:00。未传追加预算，未改原计划；首开门记录及MP4 SHA在恢复前再次核验不变。此时仍待三个剩余单元真实完成，不能提前称lifecycle全部通过。

10:42抓袋冒烟封存：`ep8180-f1377-f1840-r001-a02`有效0/1、926步stage_timeout；新进程从1377初态恢复（roundtrip/stability均true），初始位置`[6.9179906845,0.1731607467,0.0053070933]`、四元数`[0.0000669369,0.0000198546,-0.4360370934,0.8999288678]`，policy_reset一次，926次模型预测/实际动作完全相同，held真值0次。新恢复耗时527.192秒；暂停尝试的trace保存到`interrupted/ep8180-f1377-f1840-r001-a02-c6e1e86adeee41c39bf21be6ebef39fe.jsonl`，其四事件为start/refresh/restored/stop、全部tick0，SHA `c50ea932564e1453799260d0b7900f6071abd93b6cae80d4f0cd6e714a86ef64`。恢复后没有重跑开门单元，开门record/MP4摘要仍完全相同，16项执行源码SHA无变化。

抓袋MP4：H264、672×448、30fps、926帧、30.867秒，1840325 bytes，SHA `2d9763139c08a746043de6cd1da8b982b5056a613e30ef9dfff26bb54d8c6470`；trace 3143960 bytes，SHA `d633172b6102a51c467df4f81887b673d8205cc3ca4d63479bf5c0d3edb93bf9`。已查看第0/925帧：第0帧为1377正确袋子视角，消除了旧作业首帧微波炉视角失配；末帧袋子仍在台面，手臂靠近但没有物理抓持。其余关门/开机仍在运行，初评尚未开始。

10:47独立failure_audit派发：GPU0原完整任务评估77823d6fe972正常完成10/10；同卡其他进程仍保留，原BenchmarkManager预览实际free32276MiB≥required16000MiB、ready=true。通过原`/api/benchmarks/preview`200与`/start`202提交`official_stage_failure_trace`，实际job `20261201-104720-55181692` running，产物目录`outputs/benchmarks/web/20261201-104720-55181692/`。source8180、capture001920-c8eb0e81、max_actions2610，seed42/propagation4/roundtrip.002/stability.003/position.03/yaw.03/hold3均保持冻结。仅两导航原动作误差测量及1377连续动作的抓持约束诊断，未使用这些原动作代替任何GR00T成绩，不采集已完成官方候选、不重认证或发布派生状态。此时尚无终态结果。
