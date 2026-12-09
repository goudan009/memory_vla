# V0.1 execution progress

## 2026-12-08 v098 / strict-recovery-preflight — BLOCKED

实际A100空间71.77GiB、GPU2/3为32/36MiB后，按保存的正式工程request仅提交一次start；HTTP400返回`use next unique Workbench V0.1 training identity`。未重复CPU验收。已实证start先写submission_pending并同步metadata，allocator将当前Train002回执计为占号返回3，进而拒绝自身身份；A100无train002目录，jobs无该作业，无真实PID/step。需要云端修复pending预留与身份门禁的接线；未改号、删回执、绕过入口或改业务代码。正式20k尚未启动，GPU0/1及其他作业未动。完整证据：workflow/launch-v098-blocker-20261208.md。

## 2026-12-06 v097 / 6k-paired-tenstate — COMPLETE

04:01收尾：六job complete、10不同认证held-out起点、10有效0成功10失败0 invalid，均stage_timeout；原seed/state_ref/预算/语言/TE on RTC off及官方在线FOV不变。10个MP4真实Range206/1024bytes且FFmpeg全片decode exit0；现有前端通过真实API聚合为1逻辑组、10回合/10视频/complete，无浏览器验收。6k/12k/20k均0/10，成功数未显示早期优势，不能据此证明动作退化；待用户人工视频核查。完整逐回合入口见workflow/paired-tenstate-v097-report.md、结构化train001-6k-summary-v097.json。

全部消费者结束后正式stop，HTTP202后工作台stopped；SSH确认PID2150917不存在、端口5585 connect_ex111、GPU2 used32/free81120MiB。04:01只读确认train021 2560/20000 running、worker2110054 alive/GPU0,1，4k未发布、无重复eval；保留其4k同十态待发布事项，未提交未排队，不空等。未动原训练/网络/源码或他人任务，未复制/删除权重、未新增Agent。Git只读未提交。

03:46第二波四态全部complete，750/842/858/616步、均valid stage_timeout，累计8有效0成功0 invalid；新增四MP4真实Range206/1024bytes且全片decode exit0。尾轮preview200/start202：8183 GPU0 job27326e14a837/launcher1017217；8185 GPU1 job54dbe1f8ad10/launcher1017297，各原seed42及602/1102预算。全部十态已提交，保留六job显式逻辑批次，不重复前8。当前未完成尾两态，不冒称十态结束。

03:30首波四态全部complete，4有效0成功0 invalid，均stage_timeout，实际954/484/686/970步。四MP4真实Range206/1024bytes且FFmpeg全片decode exit0。第二波正式preview200/start202：GPU0 job0d559ddc756b/launcher1006762/sim1006764,1006765（8190/8187）；GPU1 job0ed20598304d/launcher1006939/sim1006940,1006941（8191/8192）。启动前4090仅598/42MiB占用；unit/state_ref/seed/budget/语言与20k原清单逐项assert一致。累计8态已提交，尾两态仍pending未排队，本轮接续至十态结束。

03:25接续实测首波job afef9e474938/70ad7bded531均running，四独立sim PID996682/996683/996852/996853已完成认证恢复并执行真实23维模型动作，实际216–225控制步、backend_error=0；首请求0.177–0.943秒，所有已记录动作23维且有限，尚无有效终局。GPU2:5585/PID2150917 ready，后六态尚未排队，本轮持续按原清单接续。原训练与冻结源码未动；以下STARTING段为历史首份回执。

用户03:10明确授权6k同十态早期闭环，用于比较12/20k是否退化，科研主题rg-v01-localization/方案rg-v01-geometry-grasp；不新增训练，不碰train021。无重复6k job，原step006000实体完整、非归档，published SHA62aa685b44ddca268d0439b7424fe5a4dca2c62b3ec23acba45b6fd908ea90aa，三片非零模型/96 adapter张量/非零out.weight，nvme3余138531012608bytes、录像卷余约1.49TiB。正式preview200/start202，GPU2:5585/PID2150917 loading；当前v096 snapshot22893e222c246b1ed4383dbf5320133f8b0f9ac3d00c38a541e0ed90a23b6341的七几何模块逐hash与训练冻结源一致，原manifest/overlay不变。workflow/train001-6k-tenstate-v097.json显式十态协议，尚未评估提交。train021 GPU0/1真实628步worker_alive，保留原进程。

## 2026-12-06 v095 / 20k-paired-tenstate — COMPLETE

02:54收尾：六job全部complete，同20k SHA十不同已认证held-out物理起点10有效/0成功/10失败/0 invalid，均stage_timeout，原seed/预算/state_ref/语言/TE on RTC off不变。十MP4真实Range206/1024bytes+全片FFmpeg decode exit0，既有前端通过真实API聚合为单逻辑批次、10回合/10视频/complete，无浏览器验收、不自行行为归因，待人工复核。完整逐回合视频入口workflow/paired-tenstate-v095-report.md及train001-20k-summary-v095.json。

无活跃消费者后正式stop HTTP202，最终5585 stopped，真实/proc/2003975不存在、端口connect_ex111、GPU2 used32/free81120MiB，4090 used598/42MiB无active eval。停止首次不完整请求超时，对账后以完整pid/start_ticks/port/checkpoint正式受保护请求成功，不强杀/重启。收尾独立只读发现并发客户端已启动b1k2026__v0__v00__train021，GPU0/1 PID2110054/2110055，工作台running47/20000；本Agent未提交、未改动、未重复派发，未审计其配置/授权来源，不能继续报告其全局未启动。Git只读未提交；本轮无源码/网络/训练改动。

02:35第二波全部complete：8190/8187/8191/8192实际750/842/858/616步，均valid stage_timeout，累计8有效0成功0 invalid；新增四MP4真实Range206且全片decode exit0。尾轮8183 GPU0 job5e5c0689764d/PID977459、8185 GPU1 job0013e37dc3b9/PID977531均preview200/start202，保留原seed42及602/1102预算，各单环境，不擅改为seed43。全部十态已正式提交，六真实job ID显式清单支持既有v094逻辑聚合。

02:19首波两job均complete：8182/8188/8181/8186合计4有效0成功0 invalid，均stage_timeout，实际954/484/686/970步；四MP4真实Range206/1024bytes、全片FFmpeg decode exit0。第二波GPU0 job3084639af005/launcher965583/sim965585,965586（8190/8187），GPU1 job1552251ecb20/launcher965729/sim965731,965732（8191/8192）正式preview200/start202，unit/state_ref/seed/预算与12k逐项相等。累计8态已提交，8183/8185原seed42保留各单环境尾轮，未提交未排队。原5585 ready继续复用，本轮不退出丢后续。

02:03正式preview/start成功，A100 GPU2:5585/PID2003975 healthz HTTP200，实际命令加载step020000，96个kinematic_spatial张量、out.weight非零；七个geometry源码逐hash与训练冻结源一致。4090 GPU0首波2cdc6059abce/launcher952409（8182/8188），GPU1首波91a083f57a2f/launcher952559（8181/8186），两批均running，四独立env已创建；原state_ref/seed/budget/unit逐项assert同12k，未改科学协议。尚无有效终局，后六态pending_not_queued，本轮持续接续。

类别科研，主题rg-v01-localization，方案rg-v01-geometry-grasp。用户明确批准20k十态，plan-v095.json；本轮只评估不训练。当前无Dot重复作业，V0.1训练已complete/20000，指定SHA925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da。A100 GPU2空闲，双4090各空余>32GiB，真实compute-apps为空；评估卷余1639294599168bytes，历史12k整批50371678bytes。正式推理preview HTTP200，原不可变snapshot e451f82652224d2035ba054e224bbf14b9c2f72294696a63037d2de2f8befa72、GPU2:5585，保持原geometry manifest/overlay。十态同原source/seed/预算请求显式预注册workflow/train001-20k-tenstate-v095.json；未提交项标pending_not_queued，不冒称排队。V0.0磁盘及入口仍阻塞，不提交；Git只读未提交。

## 2026-12-05 v094 / result-video-and-logical-group — engineering COMPLETE

用户报告页面看不到十视频。真实jobs API的V0.1 artifact run错误只发eval001 basename，真实Range404；完整v01目录206，env索引/白名单/MP4均正常。最小静态适配绑定注册folder已实际生效，无需重启管理服务。后端同因一行修正+CPU回归已完成，当前内存进程未reload，待正常安全窗口，不冒称原始API已热更新。

现有显式manifest经同checkpoint/阶段/协议/语言/源码核对后只读聚合，V0.1 12k一组10回合0/10，保留原六job/视频/seed/source；00812k/20k已有显式清单也各自10态1/10。原作业与物理文件未改/迁移，组内标注回写原job/unit。真实Firefox逐十回合播放672×448/error=null，十个实际视频URL Range206/1024bytes，详workflow/live-browser-v094.json。Node35passed、Python21passed、三Benchmark五屏宽录像浏览器PASS，准确diff与部署边界见workflow/local-v094-results.diff、results-v094-report.md。主训练18056/20000 running、PID259039未动；无GPU作业/Agent/评估重跑，Dot基线调度未动。Git只读未提交。

## 2026-12-05 v093 / tenstate-summary and release-dedicated-inference — COMPLETE

17:44原生逐批确认eval001–006六job全部complete；同一12k SHA、10不同认证held-out状态、原seed/预算/state_ref与008逐一配对一致，valid10/success0/failed10/invalid0，均stage_timeout。尾轮8183/8185分别602/1102实际步，无重复。全部十MP4已ffprobe+全片FFmpeg解码exit0+工作台Range206，准确逐回合入口见workflow/paired-tenstate-v093-report.md，结构化完整记录workflow/train001-12k-summary-v093.json；待用户人工视频复核，不自行定性失败原因。

确认无5585活跃消费者后，正式/api/inference/stop HTTP202；真实SSH复核/proc/987491不存在、5585无监听、GPU1显存32MiB/free81120MiB，专用推理已释放。GPU0其他用户仍8747MiB未触碰；GPU2/3原训练各43021MiB，PID259039存活，实际16695/20000、LR1e-5、最近50步1.85769s，剩约1.71小时另加最终保存。未改/停训练、未部署源码、未新增Agent。

V0.0独立严格匹配基线仅完成真实候选配置和Dot接续交接，未提交/排队/占编号。旧V0.0门禁仍需最小恒定20k/保存策略/真实能力复用接入，精确位置见workflow/dot-handoff-v093.md；磁盘当前57.38GiB、扣原训练最终保存后预计新基线四保存至少缺61.68GiB，未删权重。待原V0.1完成GPU2/3释放与合法存储/入口就绪后由Dot去重正式preview/start。完整本轮receipt-v093.json。Git只读未提交。

## 2026-12-05 v093 / paired-ten-state — remaining six in progress

17:29尾轮已正式提交完成，preview HTTP200/start202：8183 GPU0 jobdb6c5e31e069/PID740782/eval005；8185 GPU1 jobfa320136ad70/PID742199/eval006。各原配对seed42与预算602/1102，未变科学配置。eval003/004四态已complete，原生valid4/success0/invalid0，累计8有效0成功；新增四MP4均HTTP206、ffprobe及首帧解码成功。总10态已提交不重叠，5585留待尾轮结束后核对消费者正式关闭。仍在本轮持续接续，不把任务丢给空闲会话。

17:22:29四个真实环境已通过恢复且执行模型动作，8190/8187/8191/8192实际control_tick72/66/48/46，backend_error均0；不是仅启动进程。六part来源/seed/预算/语言/stage_selection已与v085原清单逐项assert相同；前四state_ref逐一相同。A100实际磁盘仅余61613006848bytes；保留本次最终约24GiB保存后，新基线约95GiB四保存预算预计至少缺61.68GiB，交Dot先解决合法存储，不删其他权重。主训练15722步、LR1e-5、最近50步1.84170秒。

沿唯一现有Agent接续v092同一逻辑批次。原生eval001/002确认8182/8188/8181/8186四态全部valid、0成功、0 invalid、stage_timeout，不重复。四份真实MP4均ffprobe可读、首帧解码exit0、工作台artifact Range HTTP206。12k SHA94fef9f5e2489bee88b88fe6505139c2c03d7759cd9232a399458ce967793bbb不变。

17:13:04/07正式preview/start已通过，GPU0 job2bc9dbd9b2e6 / eval003 / launcher729866 / sim729868,729869（8190seed42/8187seed43）；GPU1 job8906ac893461 / eval004 / launcher730013 / sim730014,730015（8191seed42/8192seed43）。启动前两卡空余>32GiB，复用GPU1:5585/PID987491；17:18原生unit_start四条存在，仍在认证恢复，未有模型终局。未部署/改活动源码。尾轮8183与8185均原配对seed42，现有双环境入口会递增seed，所以各单环境保留协议，不为凑并发造重复回合；尚未排队，待对应GPU完成本轮立即正式提交，本轮不在启动后退出。

新V0.0严格匹配基线只准备，不提前占GPU2/3。真实V0.1仍running、17:17约15656/20000、worker_alive；GPU0其他用户PID2438073未动。工作台下一候选V0.0 train003未预留/未提交；准确候选配置workflow/matched-v00-baseline-v093.json，从冻结实际v090请求去除全部geometry/adapter，保留原通用N1.7、原split/采样/seed42/恒定LR1e-5 warmup0/effective64/20k/4,6,12,20k保存。现V0.0入口旧配方/保存/凭证门禁未接通，准确文件行及最小工程接入交workflow/dot-handoff-v093.md；不冒充已可启动，不复制V0.1预检，不改当前运行源码。Git只读未提交。

## 2026-12-05 v091 / camera-geometry-audit — engineering complete, historical K unquantified

用户授权的有界CPU只读审计已完成，独立计划workflow/plan-v091.json；未改v090正式训练、源码快照、配置或标定，未占GPU/启动仿真，无新增Agent。真实冻结manifest SHA d5e06dfcf29bfb7c0adf7ef966710375354b3ac9c62ef320b13ca33610b72f5e与本机副本一致，四个实际冻结geometry源文件哈希一致。官方replay头部aperture40、720²，在线224²默认较窄；原始FOV99.2709°对63.3907°，实际代表性裁剪后约96.3°对60.7518°；腕部两端裁剪后均约60.75°。训推同一FK+mount生成外参，历史pose仅交叉校验；复用8态最大平移1.4191e-6m、旋转0.0140767°。

仅取缓存历史8000/8001/8002三个episode各一帧，9张真实RGB及实际夹爪visual mesh候选投影。遮挡/轮廓歧义导致独立可靠3D→2D点对应0，逐相机像素/归一化误差均null而非0；历史K仍未确证，不扩大盲查。实际64token/view焦距±5/10%输入敏感性最大射线变化1.4693/3.0169°，沿线投影变化3.3366/6.8659cm；这些不是落爪误差或成功率预测。本次未发现可证实实现错误，按用户方案B继续训练。10:10:37+08工作台只读核对train001 step1332/20000、running、worker及supervisor alive、GPU2/3、PID259039。完整数值/9张叠加/来源及限制见workflow/audit-v091-report.md与receipt-v091.json；Git只读未提交。

## 2026-12-05 v090 / formal-training — running

09:33:08+08最后原生读取step63，实际LR仍全为1e-5。最新第14–63步50步均值1.6628959s/step、38.4871samples/s，包含一次10.4312s数据等待较长的更新（均值data_wait0.4190s）；修正初步ETA为剩余9.21小时、北京时间18:46左右，加上尚未覆盖的完整保存耗时。前述30步8小时估计保留为早期值，以本条较长真实窗口为准。无工程改动或训练参数调整。

结束本轮前正式工作台再次确认step45/20000、state=running、worker_alive=true、supervisor_alive=true，GPU2/3不变。正式20k已实跑，无待科研批准事项。

09:32:10+08实测已running，累计optimizer step1→10→31，两个rank连续更新；31步所有实际lr_used均1e-5，总样本1984，两个rank cursor各992。第2–31步30个热步均值1.4438835s/step，44.3249samples/s，峰值分配40.5181GiB/rank；当时工作台宿主占用约43019MiB/卡。几何node_in.weight两rank均有非零梯度0.0001416471及标量更新0.0000126809，全局梯度范数0.2507890；日志无Traceback/OOM/nonfinite。初估剩余8.01小时、北京时间17:33左右（未包含尚未发生的四次完整checkpoint保存耗时，后续以实时ETA为准）。已有queue supervisor继续监管，未新增Agent/巡检。完整实际回执workflow/receipt-v090.json。

类别科研；主题rg-v01-localization / 方案rg-v01-geometry-grasp。用户正式批准方案B，实际授权文件workflow/calibration-decision-v090.json经artifact-f7a9692811a91cd9fa4571c6传输完成（job c848b399256701b10df9，1134 bytes，A100 SHA5675b97048c6a1ca4e5b962e05b0c2ac8e395cfeeed557757f28de86906c817c）。历史发布K未确证仍false，采用官方回放配置重建真实标定作为本次明确科研假设；旧manifest/验收记录未修改。

正式HTTP preview通过，scientific_decision_required=false；复用v088真实inputs/model及v089四步严格暂停恢复证据，未重复验收。正式start仅提交一次，真实job b1k2026__v0__v01__train001，launcher258987，rank259039/259040，GPU2/3。首份回执state=starting/step0，不冒称已有更新。输出A100 /nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001；job.json SHAd92984efeb1abb58992ac7e2dfa01e4490eb0393ceb4bad42a4c9ee0ba416783。

锁定原通用N1.7（base SHA6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d）、原008抓袋180/20及binding9fc5d858c1c807883dbffa2dc0ea7e4769dff7648ff50ff66aba50013959598c、seed42、LR1e-5 constant/warmup0、state_dropout.2、2×micro8×acc4=64、20k、完整保存4/6/12/20k。冻结runtime digest3964519a0e685fc77f2fd2fd978253644a37d9f606ec7f915de5ec1947b937a2，recipe SHA11db459e354d04fecfefa709e42c1923ed3328daec5d89da2c1e6b5a3842536b；没有代码/架构/动作改动。GPU0其他用户PID2438073未动，GPU1未使用。磁盘启动前约129GiB，四保存点预计约95GiB。现有queue supervisor已确认alive/status=training，未新增监管。真实图谱revision62已绑定本job，方案状态验证中。Git只读，未提交。

## 2026-12-05 v089 / integration — engineering

Topic/scheme: rg-eng-resume / rg-eng-resume-stage (actual research graph revision60 binding). Continue the original single Agent. Git is read-only; no commit/fetch/branch or permission changes.

- Isolated integration at `/tmp/memory-vla-v089-integration-Gbimut`; cloud d10986a + 39d72b9 identity/path prerequisites reused. Original local held-out/stage restore extensions preserved. No network/action/geometry architecture changes.
- CPU isolation regression:70 passed/8 skipped (7.13s); production same suite70 passed/8 skipped (6.88s), plus targeted24 passed and evaluation/stable suite36 passed. Skips are local native-environment availability, not GPU acceptance. v088 real inputs/model receipts reused without rerunning them.
- Standard source publication:128 files, digest3964519a0e685fc77f2fd2fd978253644a37d9f606ec7f915de5ec1947b937a2; metadata e8e62f77ffa8744bf253644ff1f4007f9fd5087cb5bbf474834a6b894e000897. Immutable snapshot, never overwrite shared old live or frozen jobs. Management service reloaded once only after no active workbench GPU jobs and KillMode=process verification.
- Actual engineering job `b1k2026__v0__v01__train001__preflight001`: GPU2/3 rank PIDs202357/202358, actual steps1/2 LR1e-5;2×8×4=64, native GFLOPS estimate warnings are not throughput evidence. Step2 warm-window1.5741s/40.7367samples/s is only one interval, not a reliable20k ETA.
- Standard auto pause at2 completed; full checkpoint SHA22506f0bec7f206d5eb5e74bcf944026475d5b9d120fff7544b5ced23829d9d1,25567772016bytes. Contains model,Adam,scheduler,trainer step,both RNGs/both data cursors. Both original ranks exited normally. Standard resume preview accepted with engineering_revision=false/discarded_unsaved_steps=0; resume submitted once, reconciled after HTTP60s timeout, launcher215350/ranks215401,215402. No duplicate submit.
- Formal independent identity `V_0_1 / b1k2026__v0__v01__train001`, original generic base, exact Train008 stage binding9fc5d858c1c807883dbffa2dc0ea7e4769dff7648ff50ff66aba50013959598c and data manifest2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786 verified. Budget20k,seed42,LR1e-5 constant/warmup0,state_dropout.2,4/6/12/20k full saves. Formal20k NOT started.
- Historical K remains unverified in the real manifest. Official replay720/480 measured profile is real but not historical publication proof. Only engineering use is authorized. Formal start explicitly blocks absent historical proof or explicit user approval of reconstructed calibration. No invented approval record.

## 2026-12-05 09:16 v089 / preview — engineering complete, science decision pending

Actual strict2→4 recovery completed; finalcheckpoint6cd05aa602785a5b96dd0d2d68b8cd97bef08711cce9a523c897151c88b70929,96savedgeometrytensors/buffers,allranksupdated andexited.619Adamstates/rank restored at2;sampler64→128/rank,256totalsamples,LR1e-5allfourupdates. WorkingCPU70passed/8skipped. OfficialformalHTTPpreview passed beforeandafter protectedcleanup. Actualaccepted_preflight validatedbothrealweights andarchivedevidence,fingerprint8615289056686f2a974f9f1a1e677772e2667ed81544c216539ea679a6dcb6a2.

Onlyownengineering2/4step temporaryweighttree permanentlyremoved usingpreview/confirm `/api/training/delete`;notrecoverable. EvidenceZIP/identity/model-statehashes/logs/metrics/resumeevents archived andlocalexecutionreceiptpreserved. ArchivedacceptanceSHA4d975ef29344cb64e6280e36373a13c9c1c5c298d0d057ac4ba6b9d2c68d644a. Freedengineeringweightspace;diskactual138502987776bytes (~129GiB);fourformalcheckpointsestimate102271088072bytes (~95GiB),margin~34GiB. Otherweightsnotremoved.

FinalGPU2/3free81120/81117MiB;noownactiveGPUjobs/noformaljob. OtheruserGPU0PID2438073untouched. Formalrequestready:workflow/request-v089-formal.json. Onlyremainingdecision: historicalKproofnotobtained;explicitlyapproveofficialreplayreconstructedcalibrationasthisrun'sscientificassumptionorwaithistoricalproof. Noapprovalwasfabricated;noformalstartattempt/bindingcreated. Exactcontinuationworkflow/resume-v089.md;report/diff/receiptinworkflow/integration-v089-report.md andreceipt-v089.json. Gitread-only,uncommitted. Noextraagentsorworkflowscheduled.
## 2026-12-05 v092 / paired-ten-state — running, 4/10 submitted

16:35四个真实环境均已收到并执行有限23维物理TE动作，首请求0.195–0.934秒，backend_error=0；首回合属于正式十态，不另计冒烟。真实几何guard检查raw61及三RGB，未绕geometry。生产完整CPU回归最终116 passed/10.97s。实际train14143/20000、70步均值1.8038秒、LR1e-5，两个rank不变；推理GPU1约6781MiB。真实首请求/步数/吞吐快照workflow/first-request-v092.json，终局有效数尚未返回。UI沿精确train001图谱继承，直接eval link不受后端支持（400），未改状态文件或伪称保存成功。

工程：V0.1正式推理与多来源阶段路由；科研沿rg-v01-localization / rg-v01-geometry-grasp。云端六提交精确diff已隔离语义合并，保留本地v090/heldout扩展；最终CPU116 passed /10.96s，Node32 passed，生产针对性54 passed。已通过现有source sync发布独立推理冻结快照e451f826...befa72，未改GPU2/3训练冻结源3964519a...37a2及rank259039/259040。12k SHA94fef9f5...793bbb；96个保存的geometry张量、输出投影128项全非零，加载的不是fresh adapter；七个geometry源码hash及原overlay/manifest已严格绑定。A100 GPU1:5585 ready，PID987491。

16:25:37/39实际正式start均HTTP202：4090 GPU0 job9041e60adb9f，launcher707355、子runner707357/707358，8182/8188；GPU1 job2f4bb0761d8b，launcher707490、子runner707491/707492，8181/8186，每卡双环境。启动前两卡空余均>32GiB；所有state/seed/预算/语言沿v085原12k配对，TE on RTC off。16:29四条原生unit_start已存在，场景恢复中，尚无有效终局；不能以未返回指标记0%失败。十态统一清单workflow/train001-12k-tenstate-v092.json，剩余6态未提交亦未排队（现有该原生协议无等待队列，活跃GPU会明确拒绝）；不得重复前4。全部消费者结束后通过正式入口关闭5585。

16:27训练13912/20000、GPU2/3、worker/supervisor alive。独立新V0.0匹配基线未启动、未占编号：A100 GPU0 PID2438073/8702MiB是其他用户RobotWin serve8132，未有共享授权；GPU1本轮推理、2/3原训练，无可用合法两卡。未停止他人进程。Git只读，status还触发LFS只读错误，未改权限/提交。详见workflow/serving-v092-report.md、cloud-v092-diff.json和local-v092-serving.diff；待首次真实动作及视频客观验收。
## 2026-12-08 v098 / formal-training — running

用户request_id=train002-formal-start-now-20261208-0918正式交接启动。
科研主题rg-v01-localization、方案rg-v01-stage-random-sampling；沿原plan-v098
formal-training节点和request-v098-formal.json，仅global_random采样变量。
复用已归档严格4步验收及Train002标定沿用凭证，不再预检/清理/备份。
8765 preview HTTP200后start仅提交一次、HTTP202；实际job
b1k2026__v0__v01__train002，launcher3182989、GPU2/3 rank3183040/3183041。
09:25:14+08实测running step33/20000，两rank存活，显存各43019MiB；
原GPU0/1 PID2125743保留。step30 loss1.0406、LR1e-5；第2–33步均值
2.18869秒/步、29.2412样本/秒，早期剩余ETA12.14小时（未计未来保存开销）。
原20k、seed42、2×8×4=64、constant1e-5、4/6/12/20k完整保存不变，冻结源码
f90ba55579cfcb585d99c3a4b3e509eb0df55429533942128ddaa3bcdb02f3be。
既有queue supervisor已确认alive/status=training；未新增Agent或调度器。
完整回执workflow/formal-start-v098-20261208.md，未提交Git或改正式源码。

