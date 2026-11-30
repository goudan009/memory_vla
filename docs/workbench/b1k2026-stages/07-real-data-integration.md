# 07 真实 Task40 数据融合与剩余本地验收

依据 Agent commit cb6db56f7ec63a6927a99ce42b0ae78aa93686ad，真实八阶段、200条示教、1597/1600匹配、938处空白、200个旧HDF5动作逐字节匹配。数据审计完成不代表仿真状态恢复完成。旧 HDF5 serialized state 版本为 3.7.0-alpha，目标为3.9.3-post2。

## 交付目录统一
Agent 实际资源目录 /nvme3/projects/memory_vla/outputs/b1k2026-stage-audit-task040，工作台 catalog 默认 outputs/b1k2026_stage_registry。新增 publish.py 验证 registry canonical SHA、audit、原 manifest 文件SHA、真实 split、各阶段窗口数，生成只读 catalog。保持原资源不动；工作台按现有资源流程分配目标目录。先执行下面命令预览，确认后加 --write，不覆盖不同内容。

```sh
python3 -m benchmarks.b1k2026.stages.publish \
  --registry outputs/b1k2026-stage-audit-task040/task040.registry.json \
  --audit outputs/b1k2026-stage-audit-task040/audit.json \
  --manifest /nvme3/datasets/b1k2026-v0_0-task40-test04-exp01-run001/data_manifest.json \
  --destination outputs/b1k2026_stage_registry --device a100
```

真实 native 环境重新核验 action_offsets/valid_length 后才可将预览作为执行输入。此发布命令不开放训练或评估。

## 间隙语义
训练仍严格不使用未标注间隙；全选走原始完整路径。连续评估允许官方原始标注中确实存在、无任何原始技能重叠的已审计正间隙；仅原任务语言。选择的语义位置必须连续且 episode 内不存在未选/未匹配技能穿插。transition_gaps 仅为溯源，不把示教动作插入在线评估、不传送、不进行帧数对齐、不将间隙归入任何技能。stage_runner 保持物理状态，由模型自主过渡。真实 goal/precondition 必须允许这种过渡；当前严格入场判定若不满足，需按真实谓词语义验证调整，不能用此规划放宽替代实际物理验收。

## 仍需本地完成
- 运行合并后全部 CPU/native 测试、真实 sampler 的 split/stride/shard/cursor 核验；发布真实 catalog。
- 按现有工作台受控流程核验旧raw HDF5 scene和状态兼容性。先验证验证集（8180..8199）单条完整 replay/中间状态，不用训练集冒充 held-out；若旧 state 直接恢复失败，验证基于兼容初始场景和原动作重放重建新版状态。报告真实失败原因，不将 numpy 载入成功等价为物理恢复成功。
- 实现并验收 Isaac backend、技能谓词和状态/目标引用，接入 stage_runner。保持单元独立 reset 与连续不 reset。真实回合预算需用户批准。
- 训练端 stage_binding 接入生产 prepare/worker/validation，包含独立 preflight、远程 snapshot、resume/source digest；现有预检和活动作业不得被新源码 silently invalidated。评估端实际诊断 job 和 sidecar/video 路由接入原 manager。完成真实验收再开放 capability。当前仍是 fail-closed；未启用生产执行。
- 浏览器回归和受控部署到8765。不要为UI测试启动真实作业；不要重启活动服务。
