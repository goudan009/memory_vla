# 18 官方快照扩展至八阶段及闭环验收

17报告已通过官方视觉回放、动态状态提取、正常30Hz恢复以及227个原动作开门。官方与本地HDF5逐字节一致，无需重新下载、无需再做16号任务，不开发旧状态迁移。训练端14报告和原冻结凭证保留；本轮0步正式训练。

## 已提交的代码

- e3c8a45：official_stage_store.py / official_stage_certify.py，复用已经通过实测的og.sim.restore、现有predicate、certify_replay_state；完整scene JSON与task bindings绑定，检验pose、controller_groups、AG、粒子/系统、物体关节及非运动学状态读回；physics-only传播、实际原动作余段。
- ef0aded：原BenchmarkManager接入official_stage_calibration和official_stage_certification；认证成功的JSON bundle走原stage_bundle、stage_native、IsaacStageBackend和工作台记录。无认证不开放、不回落full-task。旧重建协议保留历史可读，不再作为主线。
- 新增Python测试尚未在本地执行。不得把代码提交或原开门smoke当作八阶段认证。

## 1. 回归及全量候选采集

按AGENTS.md、工作台手册和现有资源/计划流程同步main。先执行：
```sh
python3 -m unittest discover -s tests -p 'test_b1k2026_stage*.py'
python3 -m pytest -q tests/test_b1k2026_stage*.py tests/test_b1k2026_snapshot_requests.py
node tests/test_workbench_stage_selector.cjs
node --test tests/workbench_adapters.cjs
```
仿真环境用原restore worker同一PYTHONPATH，不安装新依赖。保留历史3项16号实际成功证据，不重复下载或visual。原BenchmarkManager preview/start如下（GPU编号必须用实际空闲GPU替换）：
```json
{"kind":"b1k2026_stage_restore","mode":"official_state_capture","episode":8180,"max_actions":3322,"gpu":0,"notes":"采集8180八阶段官方原生候选"}
```
检查八个真实before-action起点、三个导航结束边界、真实动作匹配、物体/AG/粒子、三相机及源摘要。最终state[N]不假装被官方回调明确加载；最后技能通过实际动作末段验证。若某个候选缺失，单独记录，不伪造。保留原candidate文件；后续通过内容摘要复制到认证作业内。

## 2. 测量与认证

先用新capture实际job ID运行official_stage_calibration（同一BenchmarkManager）。复用此前780帧开门candidate的数据，但完整八阶段均需测量。请求示例（数值仅为**测量参考配置**，不构成最终验收参数或授权）：
```json
{"kind":"b1k2026_stage_restore","mode":"official_stage_calibration","episode":8180,"max_actions":3322,"capture_job":"<实际全量capture job ID>","gpu":0,"notes":"测量全部阶段恢复误差及短时稳定性","certification":{"seed":42,"propagation_steps":1,"roundtrip_atol":0.0001,"stability_atol":0.0001,"position_tolerance_m":0.1,"yaw_tolerance_rad":0.1,"hold_steps":1}}
```
calibration只执行恢复与短时物理传播，不执行动作余段、不发布bundle。报告每一候选的世界pose分量误差、关节误差、具名controller/AG/系统及物体状态差异、传播后漂移和真值。对重复恢复测量及导航目标公差给出有依据的参数建议；其中0.1m/rad在测量模式不参与任何导航判定。不要用高阈值吞掉离散状态、对象或控制器身份错误。原始示教并非一定在动态静止时切分，若短时传播改变状态应记录真实原因并修正认证策略，不掩盖差异。

校准参数由用户确认后，用同一请求将mode改为official_stage_certification，冻结实际参数，真实执行每个技能的原始动作余段。每阶段前置条件、初始目标未满足、原生恢复/传播、持续目标成功均通过才认证。新proto task040-official-playback-native-v1 与官方public-test、旧重建诊断分开；不把单一示教诊断当统计泛化成绩。报告失败阶段并保留原数据；允许独立通过的子集，未通过阶段不得选择执行。不得重新以旧场景初态重放替代。

## 3. 发布与端到端

只在实际认证job complete、真实stage_bundle.json和snapshot摘要核验通过后：
```sh
python3 -m benchmarks.b1k2026.evaluation.stage_bundle --job <真实认证jobID>
python3 -m benchmarks.b1k2026.evaluation.stage_bundle --job <真实认证jobID> --write
```
使用原workbench safe deployment流程；若有相关活动作业则保留，先用隔离实例核验。API options只列真实certified_stage_ids；全选仍走原生完整任务。实际单环境GR00T N1.7使用现有已训练checkpoint与原任务语言：先开门单阶段；再在已认证集合内选择连续三阶段及非连续两阶段，确认连续无reset、独立各自恢复、录像、阶段/衔接结果及暂停后只续跑未完成单元。模型可以失败，工程验收看真实物理执行及结果正确归档，不能伪造成功。只执行用户授权的工程预算；不得启动正式训练或修改其他作业。

最后提交新的实测报告及progress，明确哪些技能已认证、哪些失败，报告实际job、源/快照摘要与录像。正式训练用户另行启动；已有末技能配方预检只对该配方有效。当前只验收8180单环境诊断，不宣传20条验证场景均可恢复。