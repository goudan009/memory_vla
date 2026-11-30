# 13 本地运行前的完整代码接线

接续 50bfc67 / 12。当前状态 CODE_READY_FOR_LOCAL_VALIDATION（尚未通过GPU或物理验收，不是 COMPLETE）。ChatGPT 只能读写 GitHub；未访问本机、未启动任何作业、未部署8765。以下代码为首次执行准备，必须运行测试和处理真实接口/物理差异。

## 已接线
- Stage engineering 预检→最终 checkpoint held-out validation→正式 partial 训练。正式请求必须带同一训练号的实际预检ID，stage selection/stride/data/source/recipe fingerprint精确匹配；验证最终预检checkpoint实际全rank参数更新、暂停点optimizer恢复、同stage binding的真实验证报告。无证据拒绝；不自动清理stage预检。全选不改变原链路。训练UI向既有prepare/start传递选择；阶段预检默认4步/暂停2，正式仍按既有科学配方6000步等约束。
- 新版原始场景重建：已有 restore BenchmarkManager 增加 native_stage_certification mode，按8180原始动作连续重放，实际采集候选状态、物理真值、导航端点；恢复后重新执行原技能余段，检查初始前置条件、目标未满足、往返/稳定、持续目标成功。只有通过的 occurrence 写入可用集合；失败保留原因。此协议是 **重建诊断场景**，不声称旧3.7状态物理等价或官方public-test。
- 物理认证产物 stage_bundle.json 与 snapshots/*.pt，绑定原registry、raw HDF5、源码、实际资产版本、控制器与场景、实际回放结果。经 stage_bundle CLI 发布已通过的原job到只读catalog，不能伪造boolean或客户端路径。部分认证仅开放该阶段；完整任务仍走原官方路径。
- 原 launch manager 和 runner dispatch 诊断，复用同一 N1.7 WebSocket/temporal ensemble、原生观测预处理及单环境控制。阶段预算=2×原标注时长（含前序过渡空白）；原任务语言、真实30Hz录像。连续不reset，非连续每单元恢复。只选择真实认证过的阶段；当前单个held-out源8180，UI序号0在阶段模式指该示教，不是公共测试0。技能语言、多环境仍拒绝。
- 原 job archive/status/result page 关联真实诊断单元、录像、阶段成功率/衔接；暂停保留终态单元，续跑仅补完冻结计划，不在同一个诊断记录追加新预算。需要更多次数另建新诊断，避免改变统计分母。官方Q不混用。

## 本地只需实际执行的步骤
1. 按12登记4090→A100固定传输并校验两个文件；运行目标设备 check_stage_sampling/device_audit；安装两端catalog；同步源码。执行全部阶段单元测试、Node和浏览器回归；检查旧完整任务运行与源码冻结。
2. A100使用现有训练页面/受控API发起所选最后技能的4步/暂停2预检，完成严格恢复；用原固定验证入口验证最终 checkpoint。随后正式训练preview应通过同配方门禁；只在用户正式训练授权后start。其他阶段或Stride必须拥有相同配置的独立预检；不能以一个末技能的预检认证所有组合。
3. 4090通过既有BenchmarkManager提交 kind=b1k2026_stage_restore, mode=native_stage_certification, episode=8180, max_actions=3322, gpu=<实际空闲GPU>, notes=<简短说明>, certification={seed,propagation_steps,roundtrip_atol,stability_atol,position_tolerance_m,yaw_tolerance_rad,hold_steps}。参数必须来自真实场景/噪声校准及用户批准，不能将随意放宽误差作为成功。没有默认容差；可先用已有 native_scene_action_rebuild 模式检查连续轨迹。该命令执行的是工程验证，不是模型评估。
4. 检查报告、原视频边界和实际物理目标。通过的原job使用 `python -m benchmarks.b1k2026.evaluation.stage_bundle --job <真实完成jobID>` preview，再加 --write 发布；不覆盖已有不同认证。若未认证任何阶段，保留阻塞、定位首个实际回放偏差，不绕过状态恢复。
5. 安全部署8765，单环境从真实认证阶段开始运行一次；随后连续和非连续组合，核对视频和物理指标、暂停/剩余续跑。多环境和技能语言未开放。整个诊断与官方public-test分开记录。

测试命令：python -m unittest discover -s tests -p 'test_b1k2026_stage*.py'；node tests/test_workbench_stage_selector.cjs；node --test tests/workbench_adapters.cjs；原2026和共享工作台回归。需要固定 native Python 及真实 Isaac 环境的测试仍由本地执行。不要把fixture通过等价为真实物理成功。
