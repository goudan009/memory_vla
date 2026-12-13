# B1K-2026 Checkpoint 自动评估

自动评估是工作台工程能力，不占科研训练编号。控制器保存计划在
`outputs/shared/web_launch/auto_evaluation/`，复用 EvaluationPipeline，
不启动额外服务。正式训练 preview/start 可携带 auto_evaluation 字段；
已有正式训练/追加训练通过 POST /api/training/auto-evaluation 绑定，
JSON: {"run":"实际作业ID","config":{"steps":[5000,10000,15000,20000],"episodes":10,"scope":"training","seed":42}}。
GET 同路径查看进度。scope=training 自动遵循权重范围；full 仅允许完整任务权重；
stage 模式 API 须传合法 stage_selection。可选 inference_gpu 明确指定推理卡。

完整发布 manifest 后才派发，按累计步数处理。同权重已有评估时保守挂起为 existing，
不能视为评估完成。提交异常或重启时未知收据标为 review，不重复启动。
每个计划持久保存，使用原推理、评估管理器。当前 GPU 规则：A100 空闲显存严格大于
8 GiB，优先训练卡；4090 按 0、1 顺序，严格大于 32 GiB 时优先双环境，
否则至少 10 GiB 才尝试单环境，实际后端仍可拒绝；已有活动评估 GPU 不抢占。
单/双环境总回合预算相同，但完整任务实例分配遵循原生协议，
比较时须查看实际实例和 seed，不能当作严格配对结果。

Train009 仅支持从通用 N1.7 初始化、Task40 完整、stride1、global_random、
双 A100、有效 batch64、20000步、每5000保存。全候选锚点先洗牌，再形成 I/O 分片，
不是每次读取独立有放回随机采样。需匹配预检和真实吞吐确认。旧训练冻结源码不变。
专项评估必须通过当前阶段认证；12000步追加权重按本地真实作业ID、manifest 和阶段匹配，
禁止按编号或备注猜测。部署前测试并核对实际设备、存储和研究图谱。

## 调度与采样修正
每个训练内按保存点顺序；不同训练可并行使用两张仿真卡，启动事务串行。等待或运行的自动评估保护权重不被删除。暂停/未知收据进入人工核对，不阻塞其他计划。去重至少匹配权重、任务、阶段、seed、有效回合和实例；完整任务多环境历史结果不自动假定等价。
Train009 global_random 改为每个 epoch 重新全局洗牌、DDP rank 无交集等长消费，最多丢弃 world_size-1 个随机尾锚点（双卡 Task40 为1）；解码按 episode 分组后恢复原始样本顺序。全局采样断点带独立协议版本，不可继承旧随机分片游标。
第三张卡暂不新增正式训练编号。仅在确认真实评估与安全显存后决定是否继续训练。8GiB 是启动最低门槛，不是并行训练显存安全保证。

## 已有训练按需挂接
训练详情的「挂接推理评估队列」只处理用户明确选择的已发布或未来保存点，不默认评估每个 checkpoint。POST /api/training/auto-evaluation/attach 传 {run,config,preview:true}，确认后传同请求 preview:false 和 expected_revision。不同范围或不重叠步数可独立挂接；同协议重叠项拒绝重复；既有计划不静默覆盖。队列由原控制器持久化并调度，原 GET 和 /cancel 查询与取消。

MCP 使用 kind=evaluation 的 preview_job/control_job start，parameters 为 {operation:"queue_checkpoint",run,config}；get_experiments view=options kind=evaluation field=auto_evaluation_queue 查看队列；control_job kind=evaluation operation=cancel job_id=计划ID parameters={step:步数}。提交继续使用 preview_sha256 和唯一 request_id。评估范围、回合、种子由用户选择；require_dual_environment:true 表示仅双环境，普通模式也优先从所有空闲4090选择双环境。本次只提供 checkpoint→推理→评估依赖链，不创建独立常驻推理的排队服务。

## 独立阶段优先配置（2026-12-13）
训练提交的 auto_evaluation 可为单对象、false 或 1–16 个独立计划的列表；前端默认关闭，显式开启后推荐指定阶段。选择多个阶段时各自独立恢复、独立回合数；可另加最终保存点完整评估。MCP 未传字段仍保留历史默认行为，明确 false 则不登记。预览绑定有效配置；任何登记失败仍使用原持久化 pending 机制重试，不重复已挂接计划。已有训练每个计划分别 queue_checkpoint，取消未启动项后再附加新范围。get_experiments(view=options,kind=evaluation,field=stage_registry) 读取现有 Task40 本机阶段登记及认证情况，不硬编码阶段 ID。只选择 certified_stage_ids；完整任务与阶段诊断分别计分。

## 阶段认证修复
MCP evaluation options field=stage_registry 返回 evaluation_blocker，标明认证失效具体原因。物理认证须使用现有 official_state_capture → official_stage_certification 原生流程、审核过的校准参数和原验证集身份。认证完成后 preview_job(kind=benchmark,request={operation:"publish_stage_bundle",job_id:"<exact certification job>"})；再用同请求 control_job(kind=benchmark,operation=start,preview=false,preview_sha256=...,request_id=...)。仅完整校验通过的新证书可替换失效指针，保留旧指针历史；有效证书不得通过修复入口覆盖。未完成、错误来源、旧源码的证书均拒绝发布。

## 直接阶段评估（替代强制认证）
新建阶段评估直接读取已完成的原生快照采集结果，保留来源、验证集、快照内容哈希、在线恢复/稳定性、初始条件及目标判据检查，不要求提前专家动作成功。输出计划 snapshot_source=direct_capture、expert_replay_required=false；仍为诊断评估，不与官方完整任务成绩混用。历史已认证评估继续使用原冻结来源。MCP 阶段列表使用 available_stage_ids 与 snapshot_source_episode_id，certified_stage_ids 仅作为历史认证信息。普通代码变更不要求重新采集。
