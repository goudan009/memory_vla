# 05 阶段执行与结果协议

新增 stage_runner.py：纯控制流程，不使用 Isaac 或测试数据冒充实际成功。由本地已验证 adapter 实现 restore/reset_policy/observe/infer_chunk/step/goal/precondition/change_prompt。一次 unit 只恢复一次、只 reset 一次；连续原任务语言共享动作缓冲；技能 prompt 改变清除客户端及服务端 temporal buffer。显式逐 occurrence 步数预算、成功稳定步数；首阶段前置条件失败、入场目标已满足、物理/通信异常为 invalid；任务失败或超时后后续为 not_reached。结果带 unit_id/source_episode_id/state_ref/valid/stages/steps/sequence_success。初始状态或谓词语义及真实控制粒度必须本地核验；此处未将协议接入 native evaluator。对同时达成的阶段默认严格标记无效，待真实标注核验后决定是否需要另一协议。

新增 training/stage_binding.py：原生 factory 的独立接线函数，保持未选阶段的旧 sampler 不变。部分阶段要求冻结 registry payload、原数据 manifest SHA、实际 split、已验收能力。接入生产 worker/prepare 时必须更新源码校验范围、正式预检凭证、远程部署/队列/断点恢复和 validation 入口；目前未修改生产 worker，未开放 stage_selection。

结果页共用现有工作台。当未来真实诊断 job payload 提供 stage_summary=aggregate_stage_units(...)（protocol=diagnostic-stage-v1），适配器标记 diagnostic-stage，不显示官方 Q/完整任务成功率；展示独立/连续单元成功率、各阶段尝试/计划分母及转移。现有官方记录不改。实际 runner 产出仍需通过原 job manager 的真实 stage artifact 路由；不能把诊断 JSON 放入原 native rollout glob 冒充官方回合。回合录像映射、暂停/追加、真实状态回放待 Agent 本地集成验证。

测试：python -m unittest discover -s tests -p 'test_b1k2026_stage*.py'；node tests/test_workbench_stage_selector.cjs。CPU fixture 不代表仿真验收。无需重启当前运行服务或修改已冻结源码。
