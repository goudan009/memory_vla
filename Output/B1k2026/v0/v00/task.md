# B1K2026 / V0 / V00

## 2026-12-03 13:16补充授权（plan v063，接续v062）

单一执行Agent，用户已确认两张4090用于评估。优先006/correction001完整9k独立开门10有效回合，复用6k认证阶段、原任务语言、实例0及seed42–51、TE on/RTC off，优先4090 GPU0双环境；推理加载后实测空余>=32GiB才双环境，否则单环境或串行。远端9k路径为`train006/continuations/correction001/step009000/checkpoint`，完整性、SHA及有无等价评估仍须工作台实时核验，不直接采用用户快照当本会话实测。

Radio当前官方150k使用既有原生入口先1–2有效实例，优先4090 GPU1，尽量配对现有job90cd38c19337的实例/seed/动作执行。**不再要求等价配对11月4日旧配置**；语言或执行配置不能严格一致时标记独立原生验证，不因历史缺失阻塞006。全部正式作业归属既有工作台，先preview后start，核对真实job/PID/端口/日志；不新增框架、调度系统、Agent或轮询脚本，不等待长评估结束。

保护A100 GPU2的006和GPU3的009训练，不重启、不改参、不占用其他用户GPU0/1或Ada。006 12k依赖a26530feda318aa7ba7148c4与009 25k手动待办b12f4dfc81796727de622570保留；9k不替代12k，已有结果不重复跑。访问故障已于13:25权限恢复后解除，提交与实时限制见progress v063；下方v062的Radio历史配对限制已被本次用户指令替代。

13:33执行回执：Radio原生验证已由工作台启动job3c3f2993f3df，4090 GPU1、推理5581/PID121089、评估PID121579/121583，单环境1回合seed42→实例301，尚未产生有效回合结果。0069k完整性和无等价结果已核实，但4090无副本且既有固定传输配方缺失，因此未启动；待合规资源入口就绪后继续本计划。实时状态及证据见progress最新v063条目；不将预览或待办冒充已启动。

## 2026-12-03 白天基线收敛（plan v062，接续v061）

本轮用户明确授权实际训练与评估，旧夜间截止时间不适用。单一执行Agent；仅A100 GPU2/3与4090，保护A100 GPU0/1、其他用户进程及Ada现有作业。类别科研，主题「基线与学习率」rg-v00-lr，方案「原20k低学习率纠正」rg-v00-lr-009-low；阶段结果复用rg-v00-stage，Radio链路核对属于工程rg-eng-eval/rg-eng-lifecycle。

保留006/correction001现有GPU2训练，完整12k后认证开门阶段、原任务语言、TE on/RTC off、seed42–51、10有效回合。009/correction001从原009/step020000完整状态（SHA2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8）继续，禁止用错误append001；LR1e-5恒定、warmup0、有效Batch64，GPU3单卡micro8×accum8，目标40k、保存25k/30k/40k。保留Adam及两条原rank采样流，采用已有elastic-cursor-v1和parent-rank-modulo RNG；明确2→1弹性恢复，不冒称同拓扑严格续训。首次恢复因CUDA RNG列表格式在首步前失败，只允许一次定向修复重试，并保留错误与源码证据。

25k优先完整任务10有效回合；30k/40k按结果决定，25k与30k均无改善则建议停止追加。七批既有阶段结果不重复评估；Radio先核对11月4日成功的精确配置，无法等价配对则记录差异，不堆10回合。验收为真实job/PID/GPU/来源/LR/步数/游标及依赖登记，不等待长任务终态。实时事实及未执行事项见[progress.md](progress.md)、[本轮执行回执](workflow/daytime-20261203.md)。下方旧append001描述仅保留历史，不是当前LR授权。

## Train009 additive continuation (2026-12-02, plan v056)

用户明确要求把正式 Train009 从累计 20000 追加到 40000 步。严格“续跑训练”只对暂停作业开放；本次沿同一 run 使用追加训练入口，保留 step020000 完整 checkpoint、Adam/RNG/采样游标，不创建 Train010。锁定阶段配置：双 A100 GPU0/1、microbatch8、accumulation4、有效 Batch64、LR1e-4、Cosine、warmup5%、seed42、每5000累计步保存。追加 preview 已通过并实际提交 `b1k2026__v0__v00__train009__append001`；当前首个实时快照约 step20045/40000，终态 checkpoint 与报告待归档。详见 [workflow/plan-v056.json](workflow/plan-v056.json) 和 [progress.md](progress.md) 的 Plan v056。

## Official Radio baseline path (2026-12-02, plan v054)

The official GR00T N1.7 150000-step weights are archived under train_official/step150000 as a continuation-friendly lineage. Runtime inference remains model_role=official; no Train010 or fabricated local training run is created. Task000 evaluations resolve under this lineage at eval/task000/evalNNN so later continuation training and result lookup use the same official step identity.

The A100 Workbench registration resolves the published checkpoint at `/nvme3/projects/memory_vla/outputs/official-radio-checkpoint/turning_on_radio_GR00T-checkpoint-150000` (SHA256 `cd97a22ff74bd91838350e18fe94b48e1902d407f1256f5d48eb20befe277dc3`). In the B1K-2026 inference page it is the first `官方 Radio 权重` option, with `model_role=official`, Task0, and `version=V_0_0`; no inference or evaluation was started by this configuration step.

## 抓袋专项执行补充（2026-12-01，plan v050）

用户明确指定沿用train008、A100 GPU0并关闭其推理。旧train008/preflight001仅为无checkpoint的性能工程记录，已通过工作台受保护清理永久删除，审计回执保留；新配方预检使用同一科研预留号下的preflight002，避免覆盖历史身份。随机种子继承实际train007的42，无须额外审批。正式科研身份b1k2026__v0__v00__train008，GPU UUID GPU-182f3808-2eaa-8d68-36cf-47cc6a008d70；单卡micro8×accum8=64，其余抓袋科学配置和6000步预算不变。原工作台严格恢复及固定阶段验证通过后启动；现有120秒巡检监管预检、正式训练和三保存点验证/交接，不启动008闭环，不清理计划内权重。

## Task40 开门专项（2026-12-01，当前plan v052）

用户授权独立通用N1.7基座、仅开门skill_1、原始完整任务语言、180/20、stride1且16动作全部位于阶段内的单A100训练：6000步、Batch64、LR1e-4 cosine5%warmup、完整保存2000/4000/6000，沿用train007实际网络与阶段采样配方。真实registry解析为task040_8f4e844fcf43。用户已明确指定006、GPU1（UUID GPU-a9b38e95-c9d0-2d81-d4cc-793682058936）及seed42。核实旧006已受保护永久清理并保留归档回执；新preflight002不覆盖001或重编号007。用户清理后磁盘实测573GB继而639GB，容量阻塞解除；15:10:43提交实际预检job b1k2026__v0__v00__train006__preflight002，已暂停2、严格恢复4步及100样本阶段验证通过。正式job b1k2026__v0__v00__train006已于15:23:44提交，GPU1 worker754128已真实更新至26/6000步，七组模块更新及有限梯度已核实。既有120秒巡检持续监管与归档交接；仅GPU1验证，2000/4000/6000及必要恢复权重保留。完整任务、证据和实际请求见[workflow/open-door-task.md](workflow/open-door-task.md)。不改公共训练框架、不停止其他作业、不自行闭环或清理其他权重；最终交接统一评估Agent，等待单卡双环境10有效回合。

## Task40 stage local acceptance (2026-11-30, plan v044)

User requests all acceptance in docs/workbench/b1k2026-stages/13-ready-for-local-run.md. After target-device stage audit, use a newly allocated engineering identity for only the last actual Task40 stage, stride1 and original task language, generic V0_0 initialization, unchanged 180/20 split and two-A100 Batch64 recipe (2×micro8×accum4). Execute4 optimizer steps with complete pause2/resume and final held-out validation. Formal6000-step training is preview-only, not authorized to start. Preserve independent v042 work and every existing/frozen job; physical tolerance parameters require measured calibration and user approval. Detailed acceptance plan: docs/workbench/b1k2026-stages/workflow/plan-v004.json.

## Train005 stride and continuation framework (2026-11-30, plan v036)

The user's full Train005 task supersedes earlier Epoch presentation restrictions: expose raw frames, effective anchors, consumed decisions, sample-equivalent epochs and actual shard cycles separately. Add observation_stride1(default)/2/4/8 before native shard generation; Train005 uses8 phase0, preserving continuous16-action supervision and fixed held-out validation. Implement completed-run additive training that retains optimizer/RNG/cursor with explicit phase LR/scheduler and independent lineage; prepare Train0016000→15000 only, with no formal continuation launch or default LR choice. The latest user instruction supersedes v035 automatic launch: finish implementation, CPU sampling audit and shared Workbench regressions, then pause. No GPU preflight, strict-resume training, formal launch, enqueue or automatic dispatch until renewed explicit authorization. Preserve all other jobs, historical results and native archival. Details: train005/task.md and workflow/plan-v036.json.

## Training-detail latency optimization (2026-11-30, plan v034)

User requests fixing slow training-detail reads. Profile remote execution, payload transport and browser loading before changing the existing Workbench detail path. Keep every recorded display metric and true Epoch semantics, retain full raw evidence through its existing download, and prevent duplicate pending frontend reads. No new training, validation, services or scientific changes; deploy through the existing Workbench sync and verify measured before/after latency.

## Actual Epoch and clear Loss display (2026-11-30, plan v033)

This supersedes the v032 sample-equivalent Epoch display. Count a complete dataset traversal only after every rank has actually consumed its assigned shards for that pass, using the native shuffled-all-shards schedule and recorded consumed cursors. Never label sample/frame quotients or Trainer budget fractions as Epoch. Missing historical evidence remains unrecorded. Show Step, actual Epoch, training Loss and checkpoint-bound validation Loss as primary metrics, with separate training/validation plots; fold diagnostics, per-group errors and validation management. Preserve scientific configuration, immutable workers, checkpoints and all prior evaluation obligations; no new training or GPU validation is authorized by this UI/statistics task.

## Epoch and fixed-validation parity (2026-11-30, plan v032)

User requests the Epoch and validation functionality available in the historical2025 Workbench. Implement in the existing shared UI/API and Benchmark worker; keep train004 running from its immutable snapshot. Display truthful with-replacement sample-equivalent Epoch and actual shard schedule Epoch; do not reinterpret Trainer budget fractions as data passes. Fixed held-out validation follows the historical native five evenly spaced valid anchors per each of the20reserved episodes,seed42,unchanged training statistics, per-sample fixed noise and flow times. Record flow loss and normalized/native-inverted physical action errors by group. Preview/start from existing exact checkpoints without optimizing or modifying training data flow. Preserve all v030 evaluation obligations. Publish and accept actual results separately from CPU/browser checks,using the user's existing backend publication authorization.

## Authorized data-loading repair (2026-11-30, plan v031)

User authorizes pausing train004 to remove synchronous shard-preparation stalls. Preserve its exact scientific recipe, model/optimizer/scheduler/RNG/data cursor and6000-step total budget. Pause through Workbench at a complete optimizer boundary; implement bounded independent-process CPU prefetch with unchanged per-shard seeds and consumed cursor. Verify sample tensor equivalence, training RNG isolation, cross-shard/epoch recovery and process cleanup before source-bound Workbench engineering resume of the same run. Do not restart from generic weights or overwrite original snapshots. Existing v030 validation/closed-loop obligations remain pending and unchanged.

Train the first B1K-2026 / GR00T N1.7 V0_0 Task40 baseline for 6000 optimizer steps on two A100 GPUs, then refactor the repository into shared Workbench code and Benchmark-owned implementations. The user selected this order: finish and verify the training checkpoint before starting the broad code relocation.

Canonical run ID: `b1k2026__v0__v00__train001`. Artifacts: `Output/B1k2026/v0/v00/train001/run.json`, `data_manifest.json`, `stepNNNNNN/checkpoint/checkpoint_manifest.json`, and task-scoped `stepNNNNNN/eval/taskNNN/evalNNN/evaluation.json`. The training manifest records only datasets actually used; each evaluation is nested under its exact checkpoint and task. Task40 data remains isolated at 180 training / 20 validation episodes. Use A100 GPU 0 and 1, effective batch 64 (`2 × microbatch 8 × accumulation 4`), 6000 optimizer steps and full checkpoints every 2000 steps. Preserve the existing A100 GPU 3 job and all other jobs/resources.

The first formal training has already been previewed and started after a successful two-rank update and strict pause/resume preflight. The user subsequently authorized repository-wide code migration in parallel with that active job. Continue the active run and verify its step6000 checkpoint/report while refactoring the whole project—not just B1K-2026—according to the latest workflow plan: clearly separate shared Workbench frontend/backend/interfaces from each Benchmark's data, training, inference, simulation and evaluation implementations. The worker uses its immutable snapshot; do not restart the Workbench or alter that snapshot. Do not create a second frontend or duplicate shared code.

The prior permanent cleanup of B1K-2026 training/evaluation outputs is complete and recorded in `workflow/identity-reset.json`; historical identities remain discarded audit data and must not be reused. Shared Workbench routes stay shared, and Benchmark-specific implementations belong to their own Benchmark packages. This task includes architecture and artifact support for task-scoped evaluations, but result records must only exist for tasks actually evaluated and must bind the exact checkpoint, task/data, protocol, seed and Workbench job.
# Baseline acceptance follow-up (2026-11-29, plan v022)

User needs a usable Task40 N1.7 baseline before architecture changes and authorizes one necessary retrain plus overnight resource use. First compare already-complete step2000/4000 checkpoints with unchanged native serving against the step6000 evidence. Each checkpoint gets10 independent instance/seed episodes, across instances0/1 and seeds0..9; retain native success/Q and videos. Acceptance requires evidence of actual grasp/placement/door/heating behavior and reported complete-task success, rather than decreasing training loss. Do not label a baseline accepted while results are pending. New training, if warranted, must use the shared Workbench and matching strict-resume evidence with a new allocated run identity. Detailed findings: `baseline_assessment_2026-11-29.md`.

## Overnight baseline control (2026-11-30, plan v023)

The user reiterates retraining authorization and asks to use idle A100s. Run one lower-learning-rate control concurrently with the active evaluations. Start independently from the identical generic N1.7 base and reset optimizer; preserve all train001 scientific values except peak learning rate1e-4 →1e-5. Use A100 GPUs0/3,2×8×4=64, same Task40 180/20 split, frozen LLM/visual, tuned projector/DiT/VLLN, cosine with5% warmup, WD1e-5, state dropout0.2, seed42,6000 updates and full saves every2000. Workbench must allocate a fresh train identity and validate matching pause50/resume100 preflight before formal submission. This tests an LR hypothesis; it does not establish why N1.6 performed differently. Existing four inference ports were redundant because connection-isolated sharing is supported; preserve already-running episodes and use one service per checkpoint for subsequent evaluation submissions.

Plan v024 supersedes GPU placement above: user explicitly permits four A100 ranks if only inference is active. Explained configuration and rationale before any training submission. Prefer4×micro4×accum4=64 on GPUs0/1/2/3 with the same fused AdamW and scientific values; verify real coexistence/headroom during strict preflight. Retain2×8×4 on GPUs0/3 only as a measured-capacity fallback with its own matching preflight. No four-rank Batch128 or optimizer change is authorized by this placement adjustment.

Plan v025: user explicitly requests continuing and deleting preflight outputs. After strict acceptance and verified formal launch, permanently delete the exact temporary preflight tree through Workbench preview/confirm, retaining only small evidence/cleanup receipts. Preserve all formal checkpoints, native evaluation results, data and other jobs.

## Shared queue/resume repair (2026-11-30, plan v026)

User requests N1.7 queue and strict-resume parity before any additional training. Implement in the common Workbench API/UI and persisted device queue, preserving active train002 and its frozen source. Completed engineering preflights should automatically archive small proof and use protected cleanup after their matching formal worker actually updates; never delete active/resumable or formal checkpoints. CPU/browser tests and real GPU deployment/acceptance are separate milestones. Existing architecture prohibits an8765 restart during active training; obtain explicit HTTP-only reload authorization or wait for the worker to finish.

No third recipe is selected or submitted: the1e-5 control still needs closed-loop results before an intermediate3e-5 trial has demonstrated value. Keep current180/20, generic initialization, Batch64,6000-step scientific choices fixed. Investigate the identified serving/training image-preprocessing difference before attributing a loss of capability solely to LR; do not change dropout, scheduler, normalization or freeze scope speculatively.

## Authorized train003 overnight queue (2026-11-30, plan v027)

The user explicitly requests backend publication now and delegates selection/submission of exactly one train003 without further questions. This supersedes v026's deployment pause and provisional no-third-run decision. Reload only the8765 HTTP manager with KillMode=process, preserving active remote training/frozen snapshots, inference and simulation workers; sync new control source through the existing Workbench.

Select a single-variable intermediate peak LR3e-5, a bounded bracket between original1e-4 and current1e-5, rather than changing several unproven scientific factors. This is an exploratory baseline candidate,not a proven LR diagnosis. Independent reset from identical generic N1.7 baseSHA6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d; Task40 train180/validation20 manifest unchanged; fourA100 GPUs0/1/2/3,micro4,accum4,Batch64;frozenLLM/vision,tunedprojector/DiT/VLLN;seed42,cosine5%warmup,WD1e-5,stateDropout0.2,BF16/TF32,6000steps,fullsave2000. No architecture,normalization,sampling,language,loss or serving changes in this training.

Queue matching engineering preflight behind train002 with automatic pause50/fullresume100 and unchanged6000-step scheduler; queue formal train003 behind train002 and that exact accepted preflight. After the formal worker first updates, archive lightweight acceptance evidence and protected-delete its completed temporary preflight tensors. Preserve all formal checkpoints. Reuse the established closed-loop protocol for later exact-checkpoint comparison; no extra evaluation job or guaranteed performance claim is part of this queue submission.

## User-specified constant-LR control (2026-11-30, plan v029)

User explicitly authorizes independent train004 (after protected allocation confirmation), V0_0, notes「N1.7 Task40，LR1e-5固定学习率对照」. Clone actual workflow/low-lr-training.json; only scientific change is cosine → constant_with_warmup. Keep LR1e-5,warmup_ratio0.05 (=300/6000),4×micro4×accum4=Batch64,seed42,fullsave2000 and every other training/model/data/normalization/VLLN/action/noise choice unchanged. Reset model from identical generic N1.7 base and reset optimizer/scheduler; never inherit a trained checkpoint. User's recipe is approval; do not ask again.

Verify native Trainer scheduler support, exact300-step warmup/constant plateau and strict state restoration before formal start. Use the full6000-step scheduler for pause50/resume100 engineering preflight; clean only completed matching temporary tensors after first formal update. Record total and physical-group flow losses,global gradient norm,actual used/next LR,module updates,data coverage,memory and timing; summarize means per1000optimizer updates. Logging must not change loss/autograd/RNG/data order.

User explicitly requests fixed-held-out validation for all existing train001..004 checkpoints, overriding the default no-offline-evaluation policy for this task only. Same20validation episodes,sample IDs,noise,flow times and metric definitions; report normalized and correctly denormalized physical action errors. Run outside the formal training stream via shared Workbench. Also reuse/top-up matched native Task40 closed loops to>=10valid rounds per existing checkpoint,instances0/1,seeds0..9,temporalensemble,RTCoff,identical inference configuration; record success,Q,jitter and evidenced grasp/door/insert/heat stages. Preserve missing historical metrics as missing,not zero. Archive actual parameters/curves/results and short conclusion automatically when complete.

At intake train002 complete6000,train003 already trained2000 and saved a full checkpoint; its resume queue failed after automatic preflight cleanup. Preserve this run and existing evaluations; do not automatically resume train003. Prioritize train004 against explicit completed reference train002, not against unrelated train003 completion. Keep version V0_0,no memory/new architecture/data expansion or budget extension.

Plan v030 corrects v029's graph encoding: fixed validation and closed-loop comparison are parallel nodes, not adjacent nodes in the linear mainline. Scientific settings and acceptance are unchanged. Workbench submission binds v030.

## Epoch and fixed-validation functionality (2026-11-30, plan v032)

v032工程验收已完成：Epoch展示、固定验证preview/start/stop、真实数值/曲线/分机构误差/日志和归档接入。两个真实作业共200样本完成并核对相同样本/noise/time摘要；凭证见 `workflow/epoch-validation-acceptance.json`。当前验证由保存的checkpoint手动检查/启动，不包含自动保存点触发；其他权重的全部对照验证和闭环仍是后续实验义务。

## Scheduled recent-checkpoint evaluation (2026-11-30, plan v028)

User explicitly requests checking just the newly trained checkpoints and adding an evaluation only if none is complete or active, with one GPU/two environments or two GPUs/four environments. At inspection train002 is running beyond step3400, with a complete step2000 checkpoint SHA256 `bd2065b998bab50cc31a9da56b8bfd58b120f45ac584eb9dc98439cf01bb6f49` and no matching evaluation. train003/preflight remain queued without saved weights; train001 checkpoints already have completed evaluations and are skipped. Submit one train002/step2000 Task40 closed loop, preserving the established10-episode protocol: instances0/1, seeds0..9, five rounds per environment, temporal ensemble, RTC off, original task description, native success/Q and video24-step sampling. Use local4090 GPU0/two environments with a shared isolated A100 inference service. Preserve training and queued jobs. Acceptance for this scheduled submission is a verified real job and exact output, with results reported only when actually available.

## Task Progress migration acceptance (2026-11-30, plan v038)

User requests verification of the already migrated 2025 Task Progress, including real B1K-2026 simulation before using it for capability comparisons. Preserve all historical training/evaluation records; do not backfill missing progress from Q or goal progress. Compare the pinned original checker and ever-check aggregation with native Q and goal conditions. Use V0_0/train001/step006000 (SHA a74cb3304218b5cffaeadb59190c999df901b47ed22db24bf9e335af10b20a7b), Task40 instances0/1, seeds0/1, two episodes total, TE on and RTC off, unchanged 1.5x timeout and one shared inference service. No new training. Acceptance requires real checker transitions and independent JSON/timeline/video evidence, passing shared UI/history regressions, and an unchanged historical fingerprint. This engineering check does not establish baseline capability or statistical model superiority. Keep v037 performance preflights independent and release this check's policy service after the evaluation ends with no dependents.

# 抓袋专项训练授权（2026-12-01，plan v048）

验证去除其他任务阶段干扰后，GR00T N1.7能否学会精准抓取爆米花袋。用户已批准B1K-2026 / V0.0 / Task40，沿用train007实际阶段配方与采样器，仅选skill_3对应稳定ID `task040_1967bff4ce71`；完整任务原始语言、原180/20划分、stride1、窗口全部16个有效动作落在阶段内。独立初始化于通用N1.7基座，不继承train005或train007微调权重；网络、冻结范围、state dropout及优化器等沿用train007。

预算为总调度分配的空闲A100-B单卡，6000 optimizer steps，Effective Batch64，LR1e-4/cosine/warmup5%，完整保存2000/4000/6000及必要严格恢复状态。train007实跑是2×micro8×accum4=64；本次单卡候选micro8×accum8=64以保持microbatch和有效Batch，必须通过真实匹配预检。seed与开门/开机专项统一，由总调度确认并冻结，不能自动采用旧seed。4–6小时仅历史估计。

008仅建议号，由总调度和受保护分配器核验并预留；当前008已有不同性能预检，不能覆盖、抢号、手动迁移历史记录或复用旧凭证。工程预检绑定本次正式预留身份，不额外占正式号。A100-B UUID、唯一身份或统一seed未确认时报告阻塞；不改公共训练框架、不更改配方、不停止其他作业、不私建Git分支。

真实目标设备采样预览：训练68665有效窗口，180/180集；验证7410，19/20集，其中一集没有已标注抓袋阶段。维持原20集验证划分，明确19集参与阶段有效窗口指标，不重新切分或补样。预览不是GPU执行验收。通过原Workbench同配置preview/start/jobs、严格暂停/恢复和固定阶段验证后正式提交，记录initiator=agent、notes、真实run_id及最新agent_plan。

记录样本/窗口与覆盖率、总/分部件loss和梯度（重点左右臂与夹爪）、速度/显存、同一固定验证样本结果、完整实际配方与权重SHA及简短备注。完成后将三个实际Checkpoint ID、绝对路径、SHA、自动报告交接统一评估Agent，6000优先，其余保留作学习曲线对照；本Agent不自行启动闭环、不自行清理计划内权重。训练完成不表示抓取成功，等待单卡双环境10有效回合统一评估。新主线不撤销v047既有作业或其他Agent任务。

# 2026-12-01 overnight authorization (plan v047)

The user explicitly authorizes two formal6000-step Task40 diagnostic controls from the original generic N1.7 base: Stride8 phase0 single-A100 micro64/accum1/Batch64 with GC and pipeline2/2/1, and the audited final skill task040_b57d225aa65a continuous stride1 two-A100 micro8/accum4/Batch64 using the previously accepted stage recipe. Preserve original180/20, original task language, action supervision, freezing, normalization, LR1e-4 cosine5%warmup, seed42 and complete saves2000/4000/6000. Existing exact engineering receipts may be reused; otherwise perform only necessary matching preflights and automatically launch formal training through the Workbench persistent queue. No further user approval is required within this task. Do not shorten the scheduler or stop an unfinished formal run in the morning.

Explicitly run/reuse n17-heldout-five-anchors-v1 validation for existing/new complete checkpoints in the requested order; report stage protocol separately. Reuse/top-up the unchanged full-task protocol to10 valid paired instance/seed rounds for Train001/002/004 step6000, preserving videos and separating success from task progress. Preserve every other active job and frozen source. No additional performance sweep, LR search, new sampling framework/architecture, extra15000-step training or uncertified stage model closed loops. Retry only a determined recoverable engineering error once; report real blockers and bind all results to jobs and checkpoint hashes.

## 2026-12-02 追加训练目录统一迁移

Train007 append001 已归并为同一 Train007 实体和目录；不新增 Train 编号、不启动 GPU。实际迁移、权重摘要和路径映射见 [workflow/plan-v057.json](workflow/plan-v057.json) 与 [progress.md](progress.md)。历史追加身份保存在 `migration_archive/append001`，页面/API 使用 canonical checkpoint 路径。

## 2026-12-03 MemoryVLA Control MCP 接入（plan v059）

类别：工程；主题：MemoryVLA 工作台接入；方案：独立 FastMCP Streamable HTTP 服务复用现有 Workbench 与 CloudCLI 接口。

目标是让 ChatGPT 通过现有 Secure MCP Tunnel 读取工作台 GPU、训练、推理、评估结果，并监督固定项目内的 CloudCLI Codex 会话。服务仅监听本机，CloudCLI JWT 独立安全配置，写接口要求 `request_id`，项目、权限模式和停止范围均固定受限。验收包括工具发现、工作台数据一致、CloudCLI 消息读取，以及隔离测试会话的新建、续发和停止；不启动训练、推理或评估，不修改模型、UI、CloudCLI 或工作台调度。

