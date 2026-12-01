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
