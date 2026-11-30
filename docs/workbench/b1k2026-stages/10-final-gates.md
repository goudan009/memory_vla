# 最终运行验收：不再重复数据调查

基点 f77d794631d9e1cc492eadd34588cbda6190cf0d；09报告明确 PARTIAL。已有本机80个真实采样组合、CPU cursor/processor、浏览器回归，不重复这些调查。以下任务按两条主线并行推进，不能把CPU结果标记为物理或GPU验收。

## A100：跨设备真实审计与阶段训练
A100实际 manifest /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json。原4090 registry SHA ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0 不变；无需重新标注。经已有资源传输流程在A100提供原 registry/audit，只读运行 check_stage_sampling，使用该设备实际 manifest。新增 device_audit 命令（native Python）核对目标物理 split、全部动作SHA、视频文件SHA、视频时间范围、真实采样组合和源码摘要：
python -m benchmarks.b1k2026.stages.device_audit --registry <registry> --audit <audit.json> --manifest <A100 manifest> --native-report <A100 check_stage_sampling report> --device a100 --output <new receipt>
经受控资源传输将 receipt 放到4090 catalog 的 task040.a100.sampling.json，不覆盖不同文件。只用于预览，不能作为训练执行凭证。

在新冻结源码及独立工程预检身份下接入 stage_binding.stage_dataset_factory 和 stage_resume；仅显式选中的任务原语言，不允许技能语言或full-task回退。完成新预检的更新、暂停、checkpoint、resume与held-out validation；验证相同配置且不复用旧完整任务凭证。原全选和已有运行/队列继续使用原冻结代码。接入生产白名单前对 source snapshot 和预检指纹做精确分流；不得全局豁免源码校验。用户已要求工程改造，实际GPU预算按工作台资源与授权流程确认。

## 4090：物理状态与真实诊断
不再重复HDF5清单调查。先执行8180的兼容初始场景恢复及实际动作 replay；分别记录直接旧状态转换与新版原动作重建结果。沿用 stage_states、task40_predicates、isaac_stage_backend。先证实 state-before-action 约定，然后认证每个八阶段 snapshot、grasp/controller 状态、导航校准、余段 replay。真实不兼容时记录具体异常，禁止发明状态或改旧上游。只有实际通过的阶段可进入诊断计划；单阶段、连续三段、非连续独立先单环境。原有任务语言，实际原生控制tick和录像，真实闭环/超时/无效/恢复分开。接入 stage_job 和授权 sidecar/video 路由，保留原生全选路径。

## 部署
09报告线上8765阶段API 404，说明未加载新后端。待安全部署窗口，用原有服务管理流程先对独立实例做真实API与浏览器验收，再更新8765（不能终止现有训练、评估或冻结worker）。用实际服务 GET options/preview 验证，报告阶段是否可启动及实际job证据。只有对应工程预检/物理认证成功后开放相应 capability，不能只修改 bool。完成后更新progress.md。ChatGPT无目标主机执行权限；上述实际主机动作由本地Agent完成。
