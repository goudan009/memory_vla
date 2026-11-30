# 08 本地融合验收任务（Agent 可直接执行）

前置：07-real-data-integration.md；Agent 01-data-audit.md 已确认真实 Task40 数据。GitHub 阶段工程代码已提交，但 ChatGPT 无法访问本机数据盘、native Python 或 Isaac Sim；不能代替本地验收。保持现有工作台作业，不擅自启动正式训练/评估。

## A. 真实 catalog 与 CPU native 检查（无需 GPU）
1. 同步 main，不改活动部署或冻结快照。按07命令 preview，然后经现有资源管理创建输出目录并加 --write。核对 canonical registry SHA ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0。
2. 在拥有真实 split 的 A100 或4090 native环境运行 check_stage_sampling，使用实际注册的 manifest/固定 upstream/现有原生训练配方。示例4090路径：
```sh
/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python -m benchmarks.b1k2026.training.check_stage_sampling \
 --registry outputs/b1k2026-stage-audit-task040/task040.registry.json \
 --manifest /nvme3/datasets/b1k2026-v0_0-task40-test04-exp01-run001/data_manifest.json \
 --upstream /nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9 \
 --recipe configs/b1k2026_task40_two_gpu.example.json \
 --output outputs/b1k2026-stage-audit-task040/native-stage-check.json
```
该检查使用真实原生 sharder，对每个阶段、连续与非连续组合、stride1/2/4/8及两个split核对完整索引集合、shard长度和摘要；无模型加载。若环境依赖或接口不一致，修复并报告真实结果。进一步核验实际 batch、RNG/cursor/prefetch 与 strict resume；不得用纯CPU报告当作GPU执行验收。
3. 执行合并后的阶段 Python 和 JS 测试，核对现有 UI 的配置字段作用域、选择切换、预览和全选兼容。可使用 mock 或独立测试服务，禁止重启活动8765。记录测试结果。

## B. 实际仿真恢复（需要本地固定 Isaac 环境）
先从验证集明确选择一条完整示教（例如8180，先核对它八阶段齐全）：
```sh
python3 -m benchmarks.b1k2026.evaluation.snapshot_requests \
 --registry outputs/b1k2026-stage-audit-task040/task040.registry.json \
 --episode 8180 \
 --output outputs/b1k2026-stage-audit-task040/snapshot-requests-8180.json
```
生成的是 raw replay 请求，不是可用快照。依照03任务书检查原场景/资产版本兼容性、旧 HDF5 state_size 和 frame convention。先通过兼容性检查；如果旧 serialized state 不可直接载入，尝试从兼容场景初始状态按原始动作重放，生成3.9.3-post2原生状态。验证目标未提前满足、关节/驱动目标/抓取约束、物体和开关状态、原动作余段成功。保留每状态证据及失败原因；不得跳过 restore 认证。工程仿真 GPU 自检按工作台现有授权和预检规则执行，不抢占当前作业。

## C. 最后生产接线
真实CPU及物理验收是硬前置。以 stage_binding、stage_runner、stage_artifacts 为接线点，在原生 manager 的 preview/start 中核对并冻结真实 registry、split/快照/谓词、source hash，保留原生全选路径。训练阶段专用 preflight 与 checkpoint/续训/validation 必须实测，旧 full-task preflight 不可冒用；评估 diagnostic job 必须独立统计且关联真实视频。只有实际能力通过才开启相应 capability。详细见06清单。将本地报告、修复提交、证据摘要和阻塞写入 docs/workbench/b1k2026-stages/progress.md；无需再次设计通用组件。
