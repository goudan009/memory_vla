# 阶段单卡双环境交接

核心功能已提交e54f45e。用户最新授权4090 GPU0/1完成剩余真实验证、后续推理仅A100，并要求随后评估train007/step006000。工程原job1fe7757ed01c已complete，4/4有效、0无效；真实同卡动作重叠、独立恢复/reset、暂停后只补剩余及归档通过。train007的开机阶段10有效回合作业571fe58ece30正在GPU0双环境运行，推理在A100 GPU2；整体10回合验收仍待终态。现有回归与归档结果见progress.md，交接字段见handoff.json。

工作台沿用 `POST /api/launch/preview`、`POST /api/launch/start` 与原 `jobs/pause/artifact` 接口，不新增入口。smoke-request.json是原工程请求，不能直接重提为科研评估；train007-step006000-request.json是后续开机专项10有效回合配置，须选择当时的就绪服务再预览提交。

统一评估Agent准备首个正式配置时，使用同结构请求，将 `rollouts` 设为5、`engineering_smoke` 设为false、移除 `engineering_id`，填写实际模型/阶段备注，并从当前工作台选择同权重就绪服务；不得使用已停止的645203身份。两个endpoint必须指向同一connection-v1服务、通过原容量检查；`environment_gpus=[gpu_index,gpu_index]`，`instances=[0,0]`。这是每环境5、每阶段/组合合计10有效单元，seed按42/44/46/48/50与43/45/47/49/51映射。当前四个认证stage_id不变，其他阶段继续禁用。

暂停后的请求为 `{"benchmark":"b1k2026","device":"local","resume_from":"原评估相对目录"}`，不传additional_episodes；只补冻结计划剩余有效单元。已完成环境不再加载，无效尝试保留独立视频/trace和attempt历史，重复恢复不重复计有效分母；中步严格恢复未开放。

`stage_summary`、`stage_records`、`invalid_attempts`、`remaining_units` 是诊断字段，不映射为官方Q或完整任务成功。工程记录显式 `research_denominator_eligible=false`。父job和env01/env02沿用原checkpoint下eval目录及训练报告谱系；eng026在既有工程列表提供独立交接。工程2继续使用原catalog/selection/bundle接口，不更改其物理判据或快照。

首个正式10回合完成前，handoff中的 `release_followup_queue` 保持false。交接通过共享main文件可读取；当前团队工具没有可直接通知的统一评估Agent会话，未假定已送达或确认。
