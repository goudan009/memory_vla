# Task40 阶段工程进展

## v016 Baseline右臂动作预测异常排查（2026-12-01完成）

> 当前动作：已完成五权重1000次必要离线前向与CPU分析；新增训练0步、仿真评估0回合、GPU冒烟0次，不修改模型/科学配置。Agent Session：Codex `/root`（无显式session ID）。计划提交98c5fc1，同步基线8b5be18；其他会话改动保留。
> 类别：工程；主题/方案：评估链路验收 / 闭环与暂停恢复（rg-eng-eval / rg-eng-lifecycle）。当前图谱后端不支持绑定该类Benchmark诊断job，真实ID与证据保存在本计划/记录，未创建虚假工程运行。

| 计划节点 | 状态 | 实际完成量与证据 |
|---|---|---|
| inventory 锁定五权重和示教样本 | 完成 | Task40成功示教训练20/180、验证20/20，每轨迹5起点；权重/数据/阶段SHA及200个起点锁定于action-prediction-protocol-20261201.json；官方150k明确为Radio跨任务参考 |
| conversion 训练推理转换链审计 | 完成 | 训练不可变快照、native processor、dataset统计、实际serve_spec及N1.7源码核对；无重复累加/参考状态/统计错配证据；全部公式误差≤5.96e-8rad |
| forward 同观测原生离线动作分层采集 | 完成 | 4090 GPU0 job20261201-194445-967c4e34官方200次；A100 GPU2 job20261201-194711-579db531其余800次，均complete、worker释放GPU；全部模型200/200输入与噪声摘要相同；原始40×132及解码16×23完整保留 |
| report 越限来源与训练趋势结论 | 完成 | 五目录actions.npz/200输入sample NPZ/73600行CSV/逐关节及horizon统计/10张PNG/processor与SHA；Train007示教误差改善，闭环漂移与高频越限另列；实际执行前5步与全16步分别统计 |

最终[诊断报告](action-prediction-results-20261201.md)、[机器可读证据](action-prediction-evidence-20261201.json)及[任务书](task.md)。原eval/action_curves保持不变；后续正式评估保留记录，不加诊断回合。语法检查通过；相关pytest38通过，旧V2两测试因缺历史evaluation_protocol-v003.json失败，未修改无关数据。

归档验收：五目录MANIFEST重新生成后逐文件字节/SHA通过；官方231文件，其余各232文件，各含200输入sample和73600行解码CSV。全部数据约323MB，保留在对应4090/A100实体目录；完整清单摘要及资源ID见报告。

## v015 已有开机动作曲线诊断（2026-12-01完成）

> 当前动作：离线动作分析已完成；新增训练0步、评估0回合、GPU作业0。Agent Session：本轮Codex `/root`（无显式session ID）；机器4090，CPU绘图环境N1.7现有venv。
> 当前分析计划：`workflow/plan-v015.json`；工程“评估链路验收 / 闭环与暂停恢复”。main同步基线`1f22a985526a8227f369a68cc27c4db37554e07c`，计划提交`9730dbc`；其他会话开发改动保留。

| 计划节点 | 状态 | 实际证据 |
|---|---|---|
| inventory 同步与既有开机证据核对 | 完成 | Train007/6000 eval001 job571fe58ece30，10回合seed42–51；Train005/6000 eval006 jobda7c36740382，5个开机回合seed42–46。eval007开门和eval006关门均排除 |
| mapping 2026控制器与关节映射核验 | 完成 | 实际USD28维顺序、左右交错、23动作与61维proprio配置、开机快照controller目标交叉核验；静态最大差4.36e-5rad；完整映射/源码/快照副本及SHA留原eval |
| curves 已有回合曲线与分关节误差 | 完成 | 15/15条有效完整trace、8010步、0跳过；15份原JSONL/CSV/NPZ、150张PNG；全部预测/下发逐值一致，逐关节统计及峰值时间点已归档；单测2通过 |
| report 动作诊断归档与正式评估记录交接 | 完成 | 两组各自diagnostics/action_curves/report.md及SHA清单；全部/共同seed42–46分列。右4/右6目标越限主导原始残差，派生限幅参考与真实内部target明确区分 |

完整结论与路径见[动作曲线分析报告](action-curve-results-20261201.md)。后续已批准正式阶段评估保留现有每步动作与qpos/qvel记录，不另起诊断回合。下方18号/更早记录为历史阶段，不受本次离线分析改变。

归档验收：Train007清单177文件/183238835字节、Train005清单101文件/158737500字节（均不计清单自身）；逐文件SHA256及报告全部链接通过。工作台目录stat通过并分别登记`resource:1447539239c26fb4f33c`、`resource:27dfe20006c9067ea993`。

> 当前动作：18号补充四阶段独立闭环已终态，整体PARTIAL。eval004冒烟4单元、eval005/006初评20单元全部complete/退出0，共24有效、0成功、0无效；每阶段冒烟0/1、初评0/5。4/8认证不变，连续三阶段仍阻塞。
> 当前计划：`workflow/plan-v013.json`；实时baseline train005/step6000/8068，四阶段各1+5轮有效预算不变，另保留2条首观测失配的工程弃用尝试。正式训练0步；训练验收沿用14报告。
> 原始78ab5c5已包含在main；本次直接main协作，保留其他会话改动，不改旧冻结快照或工作台UI，不启动正式实验。

## 18 官方快照认证与诊断（独立闭环完成，整体PARTIAL）

13:20终态：`2d6edd39bc03` / eval005与`da7c36740382` / eval006均complete/退出0，各10/10。四阶段seed42–46各0/5，均stage_timeout；每轮开门858、抓袋926、关门480、开机534步。初评13990模型动作＋冒烟2798＝16788真实控制步，逐值预测/实际动作一致，未用官方示教动作代替预测。每阶段五轮初始physical_state逐字段一致，恢复两门禁及独立policy reset通过，无基础设施无效。原两条首观测失配尝试仍排除，不回填旧记录。

13:20证据交付：24单元的初态、28关节/物体/AG、恢复回执、truth、trace/MP4 SHA及播放回执保存在[完整清单](workflow/stage18-closed-loop-evidence.json)，SHA `03d5d66c0ac5354a9d571fae2881d285cb80a68dce1b41325b3a0ea6e3a3fcdb`；24视频全程解码通过。真实8765 Firefox逐项实际播放全部20段初评，全部readyState4/672×448、最短推进0.166079秒、零错误和零写请求；四段冒烟此前已播放。已查看seed46四段首末图并保存在outputs/benchmarks/stage18-final-*.png。暂停恢复已封存开门record/录像SHA再次核对不变；只续跑剩余单元，仍不支持中步严格续接。

13:20验收边界：相关pytest220通过/7跳过/6subtests，native89通过，Node selector/adapters27及阶段/共享浏览器通过；完整推理表单768px实测172px、低于200px验收线，仍失败，未改UI或放宽断言。四未认证阶段原因诊断已完成，派生候选不发布；无连续三认证阶段，不执行连续闭环。整体不能报全部通过。8765 active，A100/8765可达、Ada离线；既有共享8068 ready且PID/start/checkpoint不变，归属非本轮，不擅停。其他会话未提交UI/研究图/自动归档改动保留，不纳入本轮提交。最终成绩、录像入口、置信区间及未完成项见[19报告](19-official-stage-results.md)。

12:25：两初评组各6/10终态，四阶段各完成seed42–44三轮，累计12有效、0成功、0无效，均stage_timeout。逐步物理目标无达成，所有终态动作及视频一致性核验通过；两组进入seed45原生恢复，剩8轮继续原预算。已比较seed42/43同阶段机器人初始位置分量完全一致、关键truth相同，每单元恢复后独立policy reset；CPU连接隔离证据与真实初态复核分开保留。

11:50：初评5/20终态，新增开门seed43与开机seed42均stage_timeout。自动核验已封存单元的身份、恢复门禁、一次policy reset、三相机摘要、预测/实际动作逐值相同、28关节初态和完整MP4帧数/时长均通过。真实Firefox逐个实际播放5段初评录像，正确currentSrc、readyState4、672×448，播放均超过0.17秒，无写请求。两组继续seed43后续阶段恢复，不重复派发。19报告新增当前总表，历史段落不覆盖当前状态；完整表单768px失败、中步严格续接未支持、连续三阶段认证不足均明确保留。

11:33：初评3/20有效封存、0成功、0无效：eval005开门858/抓袋926、eval006关门480，均stage_timeout。新抓袋/关门预测与实际动作逐值一致，恢复两门禁通过、三相机摘要非空；held始终false/门始终open=true分别说明模型未完成操作。抓袋恢复469.728秒、关门425.557秒。GPU1开始seed43开门、GPU0开机seed42恢复，继续既定计划。11:27真实启动页只读确认两job→checkpoint SHA→8068/PID3433784正确关联；单独收集开门请求正确、零写。

11:20：真实Firefox逐项加载eval004四段对应MP4，全部readyState4/672×448，正确时长28.6/30.867/16/17.8秒，开机录像实际播放至0.377秒，全程零写。eval005首个开门初评已有效封存0/1、858步stage_timeout，抓袋恢复中；eval006仍在原生初始场景加载。两组其余单元继续执行，不提前结案。

11:18：关门/开机各5轮start202，真实job `da7c36740382`、GPU0、train005/step6000/eval006、父PID1635100、启动11:18:06；原checkpoint SHA及8068服务不变。与GPU1 `2d6edd39bc03`各10单元按原逐GPU锁并行，不改变4/8认证集合。20个初评单元均已通过原工作台提交，尚未终态，不提前报告完成。

11:17：官方failure_trace正常complete/1752.279秒，终态报告SHA及四阶段原因表已入19。两个导航联合达标均0tick；原携袋/放袋缺AG已由连续重建对照定位，1821建立抓持、1840/2190生成含真实AG但未认证的派生状态；2417释放后全程未放入，inside真值0次。只完成测量，不新增认证、不开放阶段。GPU0正常释放后services实测free32316MiB，关门/开机各5轮preview200，准备start；GPU1首开门初评继续模型控制。

11:16：eval005真实首观测三相机前后SHA均非空且均变化，tick0、policy reset及模型动作之前，摘要缺口已实跑验证。native CPU unittest89全通过；阶段浏览器与共用浏览器（三Benchmark/五屏宽、零真实写）均通过，完整推理表单768px失败仍保留。官方连续动作1840及2190边界均held=true/前置成立，生成两份派生诊断候选（restore_verified=false），未替换旧候选或发布认证；该诊断接近2610终点。

11:11：推理表单浏览器夹具根因已复现并修正（等待阶段索引、mock API同步共享能力与续跑记录），双服务/四环境共享及续跑检查已走过；随后768px真实布局失败：评估表单172px，未放宽200px断言，截图保存并查看，UI保持原状。Node selector与adapters27通过。GPU1初评首单元已进入恢复；GPU0第二导航完成，位置7tick和yaw34tick分别达标但同时0tick，终点XY0.0298815m/yaw0.0604219rad；不改认证门禁。携袋连续原动作诊断仍待恢复。

11:04：开门/抓袋各5轮初评经原preview200/start202已提交，job `2d6edd39bc03`、GPU1、train005/step6000/eval005、父PID1616206、实际启动11:03:40，冻结10单元、seed42–46、checkpoint及bundle摘要不变。已核对job.json、输出和新backend源码SHA `0a6917b9dac9b17cdd134b0d9b7da26029b679e5a480c370c639fd50a2c01ddb`。GPU0仍跑原官方失败诊断，未抢占；关门/开机各5轮待其正常释放。广回归220 passed/7 skipped/6 subtests（76.29秒，一项torch弃用warning）。

11:02：eval004开机有效0/1、534步stage_timeout；四冒烟全部封存并正常退出，0基础设施无效。预测/实际动作逐值一致，toggled_on全程false，初态及首末图、MP4/trace SHA入19。开门record/MP4 SHA仍不变，暂停恢复验收完成（不支持中步严格续接）。新增v013记录证据修复与初评依赖：终态后复用官方预处理修复嵌套RGB摘要，先失败后修复，相关11测试通过。两组各2阶段×5轮请求已准备，原preview等待返回；GPU0官方诊断继续，首导航最小XY误差0.674m、连续达标0tick，不放宽门禁。

10:56：eval004关门封存为有效0/1，480步stage_timeout；预测/实际动作480次逐值一致，门全程open=true，恢复门禁通过。首末录像已查看，MP4/trace SHA写入19报告。当前3/4冒烟封存，开机恢复中；GPU0官方failure_trace仍在执行，未重复认证。RGB摘要嵌套输入回归复现1失败/4通过，等冒烟终态再修执行源码，避免破坏原resume绑定。

10:47：GPU0原完整任务评估77823d6fe972正常complete、10/10封存，未暂停或抢占。重新查services及原BenchmarkManager预览，GPU0剩32276MiB≥16000MiB要求；按现有failure_audit节点提交官方定向测量，preview200/start202、实际job20261201-104720-55181692 running。复用capture001920、max_actions2610及全部冻结门禁，只诊断两导航和1377连续原动作抓持约束，不认证/不发布、不重复采集。GPU1原冒烟继续关门恢复；其他会话GPU进程保留。

10:42：eval004抓袋单元有效0/1，926步stage_timeout；926次预测/实际动作一致，held真值0次。新进程恢复门禁通过且policy_reset一次；暂停trace保留到interrupted，只有0控制步，开门record/MP4 SHA不变、16项执行源码SHA匹配。已查看抓袋新录像第0/925帧，首帧正确面对袋子，修复前的旧微波炉视角已消除；末帧袋子仍在台面。当前2/4冒烟已封存（开门/抓袋各0/1），关门恢复中、开机待执行，各5轮初评未开始；下一检查10:50前，关注关门恢复回执及GPU0原评估是否释放。

10:23：eval004 pause安全退出至paused，抓袋单元0模型控制步；首记录及MP4 SHA再次精确核对不变。resume preview200确认remaining_units3、原checkpoint/源码/seed/参数/输出不变，start202保持原job ID37f2a230b455，PID1575290，日志37f2a230b455-resume1.log。没有additional_episodes，没有重跑已封口的开门单元。后续仍需核对新unit_start/restore/reset及三单元终态。

10:19：修复后开门冒烟有效0/1、858步stage_timeout；858次模型预测与实际动作一致，open始终false，恢复门禁通过。eval004首记录/视频/trace SHA已封存，pause202后等待抓袋恢复安全退出，再原入口补完3单元。三次render已执行，但RGB摘要因嵌套观测未展开而为空，不能宣称摘要通过；当前源码绑定不变，待lifecycle完成后修正证据采集。真实Firefox验证eval004 checkpoint/8068/858步/视频关联，readyState4、672×448/28.6秒、实际播放0.579秒、零POST。8765仅HTTP安全重载至PID1566672，两评估PID/start/output不变；阶段备注线上200，两条弃用尝试已标明工程排除且旧成绩保留。共用浏览器通过；独立推理表单旧夹具仍有异步时序失败，未改生产UI，详见19报告。

10:12接续：8765及8068服务在线，GPU0原评估77823d6fe972保留（6个原生回合），GPU1新冒烟37f2a230b455首个恢复尚未完成。CPU侧定位阶段备注400为公共解析器未接终态stage_records，已补最小映射和真实临时HTTP失败/修复回归；不改UI与冻结执行源码。广回归218通过/7跳过/6subtests，阶段native unittest88通过，共用备注回归22通过，Node selector及adapters27通过。备注修复待安全重载后线上验证。

10:00更新（v012）：抽查抓袋MP4首帧仍是env.reset后的旧视角，第2帧才变为1377起点；对照官方1377 head PNG及VisionSensor.get_data/Environment.get_obs/Simulator.restore确认，physics-only恢复未刷新相机annotator。先加回归得到camera0!=1失败，再仅在IsaacStageBackend加官方评估器使用的3次纯render，读取新观测后才reset/infer；不增加物理步或控制步、不改冻结物理源码。新增前后RGB SHA实测证据。源码917a576，阶段+snapshot回归82通过/7跳过/6subtests；相机/动作backend4项通过。

旧e041099486c7和c76ce70ed9fe抓袋单元的raw valid=true记录、858/926步超时、完整MP4和日志原样保留，但有首观测失配，不能继续列为有效模型失败，验收分母排除。c76在抓袋封口后pause202，安全退出至paused；关门恢复回执通过、0控制步、unit_stop paused=true，开机未执行；原计划剩2单元。未迁移或改写旧源码绑定作业。修复后新作业37f2a230b455 / train005 eval004，attempt2、seed42、四阶段各1轮，preview200/start202，实际启动10:00:53、GPU1；待其首单元封口后做真正的剩余单元恢复验收，再开始初评。下面v010表格是发现该问题前的历史记录，以本段最新验收状态为准。

补充验收（2026-12-01上午）：main已包含051fad7/491d950，v009与v010计划已提交。不重复任何快照采集或认证；复用bundle `20261201-020825-0ea0060c`、SHA `bfe42804d5228e18d7eb3c6097d133cac3bab2c95b290d7da3f444f1eac10db8`。实际baseline为`train005/step006000`，checkpoint SHA `7840580fb240f8a5b041b4e5c0d9b4f465c0222dfc7cc382579078225983342b`，A100现有服务8068/PID3433784，temporal_ensemble/RTC off/inference_steps4/valid_action_steps16。GPU0原评估77823d6fe972保留，GPU1经原互斥入口可启动，不改锁、不重启8765。

| v010节点 | 状态 | 实际证据 |
| --- | --- | --- |
| inventory | 完成 | 8765 services/options/jobs；4090 GPU1空闲容量足够，GPU0及A100现有作业保留，Ada离线不用 |
| smoke | 1/4完成，3项运行中 | e041099486c7 / train005 eval002 complete/退出0；开门有效0/1，858步stage_timeout；H264 672×448、30fps、858帧。c76ce70ed9fe / eval003为其余三项各1轮，preview200/start202 |
| preliminary | 待执行 | 对应阶段冒烟基础设施通过后各5轮；尚无初评成绩 |
| lifecycle | CPU回归通过，真实暂停恢复待执行 | 官方wrapper/真实WebSocket codec的两/四连接交错、reset、断线、容量拒绝共3项通过；不占用真实模型服务 |
| failure_audit | 既有证据已核对 | 导航恢复/稳定性通过而原动作余段未达目标，具体逐步误差尚缺；携袋8.82mm漂移和held=false，放袋held=false；旧raw缺AG尾块，不伪造约束 |
| report | 更新中 | 19报告记录真实模型闭环；连续三阶段无可用认证组合，不跳过中间未认证阶段 |

新增阶段证据日志复用原`progress/*.jsonl`产物入口，记录原生恢复回执/初始机器人和物体状态、policy reset、预测与实际动作及逐步物理真值；源码提交4a3eb32。阶段+snapshot回归80通过/7跳过/6subtests，Node selector通过、adapters27通过。开门首轮使用原代码，初态绑定已认证快照，逐步日志从后续作业开始，不能回填为首轮实测。暂停恢复仅重跑未完成单元，不是中步环境/动作队列/推理状态严格续接。

2026-12-01：计划v008，episode8180/max_actions3322，正式训练0步。不重复16号下载或visual，不使用15号旧状态迁移。4090两GPU实际各49140MiB；外部VR进程1493945、其他会话的train002/train004模型评估及A100作业保留。采集与认证使用手册许可的同一BenchmarkManager preview/start及原worker；约03:05通过隔离实例及PID/start核验后，仅更新8765 HTTP服务，所有worker保留。

| v008节点 | 状态 | 实际证据 |
| --- | --- | --- |
| tests 新增认证代码回归 | 已完成 | 最终广回归207通过/7跳过/6subtests；仿真环境阶段unittest83项/6跳过；Node selector、adapters27项及两组Firefox通过 |
| capture 8180全量官方候选采集 | 已完成 | 20261201-001920-c8eb0e81 complete，1675.31秒；8/8候选、11个明确加载边界、33张三相机PNG、6646回调，SHA核对通过 |
| calibrate 恢复与稳定性测量 | 已完成 | 修复前后两组双重复均complete；修复后011103-1846801a/011104-545cee94八候选逐值一致，3256.29/3312.71秒，子报告SHA30f0d5cd…89ebf8；离散差异消除、传播后全部truth一致，粒子约1.65毫米官方球心偏移已定位 |
| certify 逐阶段原动作余段认证 | 已完成，4/8通过 | 20261201-020825-0ea0060c complete/3306.67秒；冻结参数不变，开门229/抓袋446/关门186/开机168原动作成功；导航0/2持续目标失败，携袋稳定性/held及放袋held失败 |
| publish 真实bundle发布与安全部署 | 已完成 | bundle SHA bfe42804…c10db8；原stage_bundle校验后发布4项，8765 stage_routes.eval=true/source8180；原评估及A100训练PID保持不变，失败四项partial请求400；03:19真实Firefox线上选择/拒绝/全选路由通过，零POST |
| diagnostic 真实GR00T单环境阶段闭环 | 阻塞 / 未执行 | train004/step6000/8064确切权重单阶段及独立两阶段preview200；start400原GPU互斥，无新job，原入口无GPU等待队列；通过子集无连续三项，相关请求400；录像及暂停续跑尚未实测 |
| report 真实验收交付 | 更新中 | [19实测报告](19-official-stage-results.md)保存实际job、SHA、失败及修复证据 |

原生粒子生命周期与差异实值记录提交b1774ff；传播后全部物理真值严格对齐提交c395f09。不修改旧冻结快照或工作台UI。任务范围与关卡见[18号任务书](18-official-stage-acceptance.md)。

## 16 官方复用路线（本轮验收完成）

2026-12-01复核：已同步main至4d2663a，原三项作业、报告摘要、候选SHA及边界图均完整，8765再次确认complete，复用有效结果。最新官方replay unittest 3通过；阶段unittest81项/7跳过；阶段及snapshot_requests pytest75通过/7跳过/6subtests通过。未重复启动GPU作业，未执行18号认证或发布能力。

停止15自研旧状态迁移，保留历史证据。main已合并1dd7c25；官方HF revision f9d2901的402800文件大小79725797、SHA a9ad4856…5812与本地完全相同，无需下载。新增unittest3通过；阶段unittest78项/7跳过，pytest71通过/7跳过/6subtests通过；按原worker包路径的仿真Python回归78项/6跳过通过。visual job20261130-230235-6a96a037、capture job20261130-231555-28423ea3均complete，0/780/1209边界及三份候选完整。正常30Hz开门smoke job20261130-232804-0627413a complete：244对象最大位置误差1.43e-6米、quaternion误差1.19e-7、28关节误差0；前置条件成立，227个原动作后open=true。日志、PNG及快照摘要见17报告；本轮无剩余执行阻塞。候选仍未认证，不发布stage_bundle或开放阶段评估；未重启8765，不影响训练端。

## 13 真实本地验收（2026-11-30）

| v004节点 | 状态 | 实际结果 |
| --- | --- | --- |
| inventory 同步与资源核对 | 已完成 | main锁内fetch；8765/A100/Ada可连接，保留其他项目和独立性能预检 |
| target_audit 跨设备审计与catalog | 已完成 | 受控入站/回传job 9120b5d5fdd233adc213 / a62fb601aece2c41bee7均complete；A100真实80-case native审计，两端catalog发布 |
| regression 阶段与共用回归 | 已完成 | 2026 Python184通过7跳过；native阶段73项1跳过；Node27通过；两组Firefox串行通过 |
| training 末技能真实GPU预检 | 已完成 | train007__preflight001：2×8×4=64、stride1、pause2严格恢复到4；两rank optimizer/RNG/cursor及更新通过；最终checkpoint20集100锚点held-out通过；正式6000步仅HTTP200预览 |
| replay 8180原动作重建与校准 | 原动作执行完成，物理失败 | job20261130-210614-abff1bcf，3322/3322；首偏差frame0，scene_file底盘yaw≈0而实际demo state[0]≈2.9913；所有操作边界未开门/抓袋/放入，不用向量长度差替代诊断 |
| certification 真实快照物理认证 | 阻塞 / 未执行 | 真实初态迁移未实现；7项参数尚无真实校准和用户批准，未伪造认证集合 |
| diagnostic 8765诊断与视频验收 | 阻塞 / 未执行 | 无认证阶段，不回落full-task；HTTP重载检查遇独立train010活动，交付前train011/012仍运行，未重启 |
| report 实际结果交付 | 已记录 | 14报告含job、checkpoint、所有摘要与失败；资源/训练结果不冒充物理完成 |

详细计划绑定benchmark v044/stage-acceptance。阶段预检权重和完整凭据保留，没有自动清理。未启动正式train007、没有新增模型闭环回合。

## 13 本地执行前的远端代码接线

- 3949351：阶段正式训练验收门槛与工程checkpoint held-out结果绑定。
- 13cae03：新版原场景重建、原动作回放、逐阶段快照及物理认证。
- fb30756：真实认证产物发布、native诊断计划、单环境闭环执行。
- 4ed18c3及后续：工作台选择提交、续跑剩余冻结单元、阶段结果与视频归档。
- 本轮只在远端提交源码；JS语法及四个核心选择逻辑断言已检查，新增Python测试、实际GPU/Isaac/浏览器验收未运行。未启动训练、未部署、未修改旧冻结快照或在跑作业。
- 重建诊断与官方public test/旧版物理等价恢复严格区分。当前只支持Task40、held-out源8180、单环境、原任务语言。实际物理容差、逐阶段认证通过情况以本地测量为准。
- 本地接力按 [13-ready-for-local-run.md](13-ready-for-local-run.md)；真实GPU/Isaac接口差异仍可能需要修正。正式阶段训练及诊断均不得绕过验收。

## 10最终关卡

8765和A100实测可连接（services/options/jobs HTTP200、A100 SSH及manifest读取成功）。此前404来自未加载的阶段后端。原systemd HTTP服务已在独立实例/API/浏览器验收后更新；GPU进程PID/start token保持不变。线上八阶段options与本机sampling preview已200，partial预览按未认证能力拒绝。

4090受控恢复预检已终态：`20261130-200005-0d64cb06`证实旧序列化state在post2反序列化报uuid:0；修复同进程fallback生命周期与一次语法错误后，`20261130-200856-512368c1`原场景加载、1个原动作回放成功，native子进程正常退出。工程认证仍failed：新版状态6517项、原记录4951项，初始等价及frame约定未认证，无模型或正式回合。证据及三次job见11报告。

阶段工程训练worker、binding/checkpoint/resume、held-out验证已接入原管理器并通过CPU/native回归；A100缺registry/audit及已登记传输配方，目标设备审计与真实GPU预检未执行。相关2026回归157通过7跳过；native阶段68项中67通过1跳过；额外旧V2回归32通过2因历史protocol文件缺失失败。新工程入口尚未再次部署HTTP或同步A100；不以本机代码测试宣布生产partial能力完成。

## 08历史融合记录

| v002节点 | 状态 | 证据/剩余项 |
| --- | --- | --- |
| inventory 同步与资源核对 | 已完成 | 锁内fetch核对main；8765 services/options/jobs、已登记资源和固定源码只读核对 |
| catalog 真实Task40 catalog发布 | 部分完成 | 本机task040.json与local sampling已发布并登记；线上API404，A100实际manifest不同，未伪造A100审计 |
| native 真实native阶段数据验收 | CPU已完成 | 80个阶段/stride/split组合；全选顺序/分片/RNG相同；真实视频processor、两split两逻辑rank同步/spawn恢复8项一致；GPU严格恢复未执行 |
| simulation 2026状态与八技能物理判据 | 部分完成 | 新版候选状态/恢复认证、原动作区间摘要绑定、八技能物理函数及单测；旧3.7状态到post2真实恢复、导航校准和余段回放未认证 |
| integration 原生产入口融合 | 部分完成 | 冻结binding及全选native归一化；未验收partial、validation和诊断追加不回落full-task；sidecar查询/授权接入；生产dispatch/source/preflight待实测 |
| regression CPU与浏览器回归 | 部分完成 | native阶段58项57通过1缺h5py跳过；相关边界43通过，Node27通过，两组Firefox回归通过；较广回归146通过6跳过1旧DOM替身失败 |
| report 结果与阻塞交付 | 已记录 | 09报告含真实资源、报告摘要、命令及未执行项；代码与报告按显式清单锁内提交main |

08历史轮次没有新科研job ID，未部署或重启8765；后续10轮次的HTTP更新及工程job见上节。CPU数据恢复不等于GPU完整断点恢复，函数测试不等于Isaac物理成功。08历史硬前置见09报告，当前阻塞以11报告为准。

## 阶段01历史记录

> 当前动作：真实数据审计、CPU回归和报告已完成，代码与报告按本次明确文件清单提交main。
> 完成量：200/200 annotation、647555/647555帧、600/600 RGB范围、200/200 HDF5动作精确对应；5条边界画面已查看。
> 机器：server-4090；Agent Session：当前Codex会话（未提供session ID，不推测）。
> 代码版本：合并e0274ae后的main；最终源码commit以Git记录为准。
> 配置：既有Task40 180/20 split，固定revision见01-data-audit.md；不启动训练/评估，无新job ID。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 资源与固定版本核对 | 已完成 | 8765三设备只读查询、复用已有raw HDF5，不下载 |
| 真实标注与语义对齐 | 已完成 | 8语义位置、1597/1600映射，3条对象冲突保留；938间隙不填补 |
| HDF5与Behavior-Skill调查 | 已完成 | 200动作摘要精确匹配，旧物理状态未认证；Behavior-Skill缺根许可证、旧API不兼容 |
| 帧与边界核验 | 已完成 | 全量索引/时钟/视频范围及固定文件摘要验证；5条三相机边界抽查 |
| 审计交付 | 已完成 | 源码/测试/报告留Git；真实registry/证据登记为resource:1ca640f81c817eba8e32，未提交大数据 |

下一步由02/03分别执行阶段采样适配与2026状态验证；本次没有开放部分阶段启动，没有更改已有作业或UI。
