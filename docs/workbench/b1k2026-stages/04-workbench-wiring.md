# 04 工作台阶段选择与只读数据预览

在 4090 工作台宿主的仓库 outputs/b1k2026_stage_registry/task040.json 交付真实 StageRegistry；可通过管理员设置 B1K2026_STAGE_REGISTRY_ROOT 指向已登记的独立资源目录。此为生成索引交接点，不是原数据目录，不提交大数据。其他任务用 taskNNN.json。

训练预览审计 task040.a100.sampling.json 同目录，字段：
schema_version=1, task_id=40, device="a100", registry_sha256, data_manifest_sha256（原 native split manifest 文件哈希）, action_offsets（真实监督偏移）, splits={train:[{source_episode_id,length,valid_length}],validation:[同结构]}。valid_length 来自真实 native dataset 的 get_effective_episode_length。两个 split 不交叉，覆盖 registry 全部示教。其他设备用对应 device 文件名。此审计只用于只读预览，不代表运行验收。

现有训练及推理评估配置共用 StageSelector；无真实 registry 时保留完整任务，存在真实 registry 才点选。非全选执行尚未验收，拒绝提交而非降级成全任务。训练窗口预览由真实 split 审计计算。GET /api/b1k2026/stages/options?task=40&device=a100；GET /api/b1k2026/stages/preview?task=40&device=a100&sha=...&stride=1&stage=...（stage可重复）。

生产 worker 和 preflight source hash 未修改，保护旧训练及验收。待 Agent 交付真实索引、审计和仿真状态后，再按总任务书接入执行器、复核恢复和预检凭证，开放真实阶段执行。当前未部署或浏览器验收。测试覆盖 task/benchmark/device 切换及完整任务兼容，不启动真实训练。
