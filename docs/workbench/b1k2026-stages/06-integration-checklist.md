# 06 最终本地融合与验收清单

当前开发已交付：StageRegistry/selection/planning；native stage sampler 与 immutable binding；诊断指标、通用闭环执行器、独立诊断 sidecar；共用 StageSelector、GET registry/preview、原训练与评估页面挂载、结果展示。以上代码不启用新的生产训练或评估能力。已有作业保持原冻结源码及原协议。

本地 Agent 完成任务01后：
1. 按 04-workbench-wiring.md 写入真实 task040.json 与 task040.a100.sampling.json（4090 工作台可读，实际数据保留在已登记资源位置）；按真实原标注扩展必要 schema，不伪造固定阶段。CPU 测试、真实 native sampler 测试、浏览器拦截回归。
2. 在固定 N1.7 环境核验每条 episode 原始 ID/长度、action offsets、真实训练/验证 split、stride、shard、cursor；全选严格对照原 sampler。使用 stage_binding.stage_dataset_factory 作为接线点；生产 prepare/worker/validation/continuation 仅在新的 stage-specific preflight、冻结 registry digest、部署和恢复一致性验收后开放。旧原生配方的已有验收与活动训练不得被新源码哈希静默替代。
3. 按总任务书03生成 Task40 独立 held-out snapshot，验证物理状态、控制器、抓取约束、初始目标未满足、原示教余段能完成；不直接覆盖官方代码。缺资源先走登记配方和预检，不擅自全量下载。
4. 将真实 Isaac adapter 接入 evaluation/stage_runner.py；每个 unit 明确 execution、source_episode_id、state_ref、goal_ref、prompt、逐 occurrence budget。计划中的 unit_id 是基础 ID，重复评估追加独立 attempt/seed 后生成唯一 job unit ID；冻结计划为 {protocol:"diagnostic-stage-v1",units:[...]}。终态记录用 stage_artifacts.write_stage_artifact 单 writer 原子写入，禁止把诊断结果放在官方 json/*.json。
5. 在现有 job manager 中为真实诊断作业声明 stage_protocol 和冻结 stage_plan，绑定 checkpoint、task、registry、snapshot/seed 和 source hash；job snapshot 可将 sidecar 的 read_stage_artifact 返回值作为 stage_summary。禁止将诊断结果冒充官方 Q/full-task SR；视频仍通过原产物授权路由绑定到实际回合。追加/暂停必须保持原配置、计划身份和已完成 unit，不重复采样。
6. 真实训练和评估能力分别验收后，再修改 catalog 返回的 capability、现有训练/评估请求白名单与 worker 选择路由。preview/start 双重校验；没有真实能力时继续拒绝部分阶段提交，不能只改 capability 开关。部署时不重启活动作业或替换冻结快照。
7. 最终验收：全选保持原始任务；单个阶段；连续三段；非连续独立评估；按阶段训练；切换 benchmark/device；旧任务历史与原生 Q 保持不变；断连/无效快照/超时/中断/续跑；实际视频与成功条件核查。

命令：python -m unittest discover -s tests -p 'test_b1k2026_stage*.py'；node tests/test_workbench_stage_selector.cjs；native 环境专门运行 test_b1k2026_stage_native_sampling.py。无实际模型/仿真验收不得宣告上线。所有结果和任务书集中于 docs/workbench/b1k2026-stages/，直接 main 协作。
