# Task40 本地融合工程与验收记录

状态：PARTIAL。2026-11-30，server-4090，接续 `78ab5c565f5d4d9c1350888b78632033916ec5c6` 与 [08](08-local-acceptance.md)。计划为 `workflow/plan-v002.json`。本次没有启动模型训练、推理或仿真作业，没有新 job ID，没有修改旧冻结快照、活动部署或 `workbench/ui/`。代码提交号见 Git 历史；同目录其他会话的 UI、报告及数据流水线改动不纳入本次提交。

## 六项任务的实际状态

| 任务 | 已完成 | 尚未完成 |
| --- | --- | --- |
| 真实索引发布 | 原 registry、manifest 与八阶段窗口数核验；已发布本机只读 catalog 并登记资源 | 8765 内存服务仍缺阶段 API；A100 自己的 sampling audit 未发布 |
| 原生采样与恢复 | 两 split、80 个阶段/stride 组合；全选顺序/分片/RNG 一致；真实视频与 processor 的 CPU cursor/预取恢复一致 | 阶段专用 GPU 更新、完整 checkpoint 严格恢复及 validation |
| 2026 中间状态 | post2 非序列化状态捕获、摘要绑定、恢复往返/稳定性比较、原动作重建候选和余段认证函数 | 旧初始场景、frame convention 的真实 Isaac 认证，以及八个可用 native snapshot |
| 八技能判定 | 固定对象、候选对象专属 grasp、Open/Inside/OnTop/ToggledOn 与导航位姿判据 | 回放校准的导航位置/朝向容差、实际物理真值和录像核验 |
| 生产入口 | 原训练/评估 prepare 校验全选后保留 native 路径；冻结 binding；阶段 validation/continuation 禁止错误回落；诊断 sidecar 查询和授权路由 | partial worker、阶段专用 preflight/source/远端部署、真实 diagnostic job dispatch |
| 工作台与回归 | 共用组件真实 catalog 浏览器检查；共用整页三 Benchmark/五宽度回归；Python/Node 检查 | 安全部署到8765、实际阶段训练与闭环、旧 DOM 替身回归修复 |

这些新增模块是待物理验收的接线基础，不表示部分阶段生产入口已经可用。`stage_capabilities.train/eval` 继续为 false。

## 真实 catalog 与设备身份

按现有 resource 查询了 hosts、4090 disks 与目标目录。目标为已有登记资源 `resource:efd03235814ae89b7e25`，目录 `/nvme3/projects/memory_vla/outputs/b1k2026_stage_registry`。先 preview，再执行相同参数 `--write`；已有同内容文件幂等复用，没有覆盖原审计数据：

```sh
python3 -m benchmarks.b1k2026.stages.publish \
  --registry outputs/b1k2026-stage-audit-task040/task040.registry.json \
  --audit outputs/b1k2026-stage-audit-task040/audit.json \
  --manifest /nvme3/datasets/b1k2026-v0_0-task40-test04-exp01-run001/data_manifest.json \
  --destination outputs/b1k2026_stage_registry --device local --write
```

产物 `task040.json`、`task040.local.sampling.json`，registry canonical SHA `ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0`，本机 manifest 文件 SHA `24d71f4d7ff2a8a5832e95598789a0dbc7f378aacecf6fe5e03c29c46d5217fc`。读盘的 `registry_options/sampling_preview` 和浏览器实际八阶段展示通过；发布不是执行凭证。

实时 A100 options 指向 `/nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json`。经已有设备 SSH 只读核对，其文件 SHA 为 `2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786`；同为180/20、ID 8000–8179 / 8180–8199，但路径和 manifest 文件摘要不同。任务书示例的本机 manifest 路径在 A100 不存在。没有将本机审计简单改为 `device=a100`，也没有为通过检查而修改 registry 原 provenance。A100 仍须在自己的固定环境核对文件、native valid_length、动作窗口并发布相应审计。

8765 实测 `GET /api/b1k2026/stages/options?task=40&device=local|a100` 均为404；`POST /api/launch/preview` 带真实单阶段选择返回400「不支持的启动参数：stage_selection」。未调用 start，未重启8765。目录发布、源码实现与线上部署分别记录。

## 原生 CPU 数据验收

固定 Python `/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python`，upstream `ace36d935b376fbf25cd56371e23877b95407c40`，Task40 既有180/20 split，horizon16、offsets0–15，原生产 shard_size1024、episode_sampling_rate0.1。沿用 `configs/b1k2026_task40_two_gpu.example.json` 的数据参数；没有提交该示例中的实验身份。

`check_stage_sampling` 验证八个单阶段、连续三段、非连续四段，分别 stride1/2/4/8、两个 split，共80个组合。逐一比较全部 anchor 索引、原始 episode ID/长度、窗口数、shard长度及摘要。显式全选的 factory 与 `ShardedSingleStepDataset` 对照：顺序、每个分片和 RNG 完全一致。最终报告：

- `outputs/b1k2026-stage-audit-task040/native-stage-check-v3.json`
- 文件 SHA `d92d2cf598747ded29a14464e7b03e670e6173a4a53e27566eb67be15832bbd8`
- `cpu_native_sharding_verified=true`，`execution_verified=false`。

在当前数据流水线源码上重新执行了真实视频/processor 检查，非沿用先前流水线版本的结果：

```sh
/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python \
  -m benchmarks.b1k2026.training.check_stage_cursor \
  --registry outputs/b1k2026-stage-audit-task040/task040.registry.json \
  --manifest /nvme3/datasets/b1k2026-v0_0-task40-test04-exp01-run001/data_manifest.json \
  --upstream /nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9 \
  --recipe configs/b1k2026_task40_two_gpu.example.json \
  --processor Output/B1k2026/v0/v00/train001/step006000/checkpoint \
  --processor-model /nvme3/models/Cosmos-Reason2-2B \
  --output outputs/b1k2026-stage-audit-task040/native-stage-cursor-check-v2.json
```

只加载既有 processor 配置及本地 tokenizer/视觉 processor，不加载策略模型权重。选择真实最后一个技能 `task040_b57d225aa65a`；为有界跨分片检查显式使用 shard_size4，生产分片另由前述检查覆盖。两个 split、两个逻辑 rank，分别同步和 spawn 预取恢复，共8项，158份样本摘要比较通过，覆盖实际分片边界；不是并行 DDP 模型训练。

| split/rank | 每种恢复读取样本 | 同步/预取相同 sample SHA |
| --- | --- | --- |
| train/0 | 15 | `81a31db1d89e9c912a260230663b50c9f5404517aec63392b85ba4de354dcb3c` |
| train/1 | 19 | `18763aa0acdb24405237d2faca85bc8f1f70ae8a0f42bb9912bec7aa1c1181f8` |
| validation/0 | 21 | `27983125482744cdc326389d5f6c42fccd3ff078575f27f8742a0cfad09bfe1b` |
| validation/1 | 24 | `48060ed07914a0d380185acc4c36d9b804e92212b3336dab210b1a26a5dc0b4c` |

完整消费游标相同，Python/numpy/torch 训练 RNG 未改变。processor 配置 SHA `9716f939961fd410ebb41b1995498315784f9da89c6643e7c2beaaa29056b910`；报告文件 SHA `13a1da1d3ef668e5cd4747d561ed7e4e2cf4e134b5e0ebadc9de9907fc2ac821`。原生 processor 提示已有 embodiment statistics 未覆盖；本检查保持原行为，仅比较相同配置恢复前后，不据此认证新归一化方案。以上报告均 `cpu_only=true`、`execution_verified=false`。

## 状态、物理谓词与诊断执行

held-out 8180 八阶段请求仍是 raw replay 请求。HDF5 动作3322、状态3323行、padded width4951，实际 state_size4479–4951；记录的 OmniGibson 为3.7.0-alpha，目标固定源码 `a8247a8cc1633fe1ca0cc66aa07243d46c64f155` / 3.9.3-post2。125个记录中的 DatasetObject 资产文件存在，但旧记录 decrypted hash 未验证。

兼容性报告 `raw-state-compatibility-8180.json` 文件 SHA `c80cf02395334d292d8e6d2c5dacc12d99c181d4caa0fb144847ffed60d6ee56`。`native_direct_load_verified=false`、`fallback_replay_verified=false`、frame convention未认证；没有将旧 serialized buffer 转成新版物理恢复成功。

`simulation/stage_states.py` 要求调用方提供已认证的原始初始场景、控制器和 state-before-action 约定，按原动作推进生成候选，不在阶段之间传送或载入示教状态。捕获新版 sim 和 robot 的非序列化状态，包含 controller_groups 与 assisted-grasp constraint；绑定scene/controller/assets/registry身份和内容摘要。每个候选须单独通过完整往返、稳定传播、入场目标未满足及原动作余段成功认证。认证核对精确源区间和原动作内容摘要；更换区间或动作不能获得凭证。

`evaluation/task40_predicates.py` 实现真实八语义位置：走到微波炉开门位、开门、走到爆米花袋、从bar抓起、持袋走到放置位、放入并释放、关门、启动开关。对象锁定 `microwave_hjjxmi_0/popcorn_bag_73/bar_byvbuc_0`；`IsGraspingState.FALSE=-1` 不得以普通 bool 转成抓取成功。三个导航目标使用回放校准的XY、wrapped yaw及明确容差，无未经验证的默认阈值。尚无真实 calibration record，不能用这些函数宣称八技能已通过物理验收。

`IsaacStageBackend` 复用固定 `BatchedEvaluator` 单环境接口；单位开始reset环境后恢复一次，连续阶段不reset；一个policy调用对应一个23维原生控制tick，保留官方temporal ensemble。多环境阶段restore及技能语言切换未验收。

`execute_stage_plan` 由现有原生job owner注入seed/video初始化和清理，使用冻结unit seed/attempt；暂停不把未完成单元计入结果，重新进入保留终态单元；真实录像引用须存在于该输出目录。sidecar不写入官方 `json/*.json`。原manager查询只对显式 `stage_protocol/stage_plan` 读取并重算summary，产物仍经原授权路由；共用结果适配器继续隔离官方Q。generic native追加入口拒绝诊断作业，防止错误转成完整任务。实际诊断dispatch尚未开放。

## 测试和剩余验收

最终阶段单测在固定native环境运行 `python -m unittest discover -s tests -p 'test_b1k2026_stage*.py'`：58项，57通过、1因该环境缺h5py跳过。包含用户指定的 `test_b1k2026_stage_planning.py`、native sharder及新增冻结binding/cursor、八技能、状态认证、backend、sidecar与提交门禁测试。模拟状态/backend测试不启动Isaac，不作为物理验收。

相关生产边界最终回归：`python3 -m pytest -q tests/test_b1k2026_stage_evaluation_binding.py tests/test_b1k2026_evaluation_controls.py tests/test_n17_validation.py tests/test_task_stage_api.py tests/test_workbench_shared_controls.py`：43通过，包含原manager实际snapshot读取诊断sidecar、无官方JSON仍就绪、禁用generic追加。训练链路native回归13通过；prefetch回归25通过。

`node tests/test_workbench_stage_selector.cjs` 通过，`node --test tests/workbench_adapters.cjs` 27通过。`python3 tests/b1k2026_stage_browser.py` 使用真实catalog、生产StageSelector/StageScope，覆盖八阶段、全选原路径、partial拒绝、stride预览、设备/过期响应隔离及1440/1024/768/390/320 CSS宽度，通过；全部写请求拒绝。`PYTHONPATH=.:evaluation/scripts:train python3 tests/workbench_shared_browser.py` 共用整页三Benchmark切换、五宽度、训练控制、结果对比/备注/人工标注，通过；写请求均为fixture。未安装新的浏览器依赖。

较广回归 `python3 -m pytest -q tests/test_b1k2026*.py tests/test_workbench_shared_controls.py tests/test_task_stage_api.py --tb=line`：146通过、6跳过、1失败；随后新增manager sidecar快照用例，并完成上述43项最终边界回归。失败为 `tests/test_b1k2026_viewer.py::test_2026_refresh_does_not_read_legacy_result_summaries`，调用的旧 `test_groot_viewer_ui.run_viewer` 不实现当前页面所需的DOM接口 `hasChildNodes`；进一步检查该替身也缺dataset。没有修改生产UI或该旧替身来绕过，也没有将真实浏览器通过等同于这项测试通过。完整回归不能记为全绿。

下一步必须依次完成：目标A100原生审计与catalog部署；现有工作台提供受控raw replay/阶段专用GPU预检入口；8180初始场景与frame convention认证、八状态余段回放及导航校准；阶段训练更新/保存/严格恢复/validation与明确source绑定；实际diagnostic job、录像、暂停续跑；安全加载8765后端与全链路验收。当前生产partial提交保持拒绝，未借用full-task旧凭证。这些是未完成项，不是已验证的不兼容结论。
