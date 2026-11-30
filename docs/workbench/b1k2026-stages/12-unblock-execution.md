# 12 剩余真实执行关卡（50bfc67 后）

11报告已证实8765上线、旧状态直接载入失败、新版场景及一原始动作回放成功。不要再次重复1步探针或比较不同版本的完整序列化向量。

## A100 资源转移：只补已有管理流程的配方

固定入站清单已提交 transfer-manifest.json：两个文件，总计4,713,039字节，逐文件摘要取自11实测报告。管理员在现有忽略的 configs/workbench_transfers.json 的 recipes 数组追加以下单项（保留其他6条；A100 project 从现有 b1k2026.project 确认，不猜路径）：

```json
{
  "id": "task040-stage-audit-to-a100",
  "kind": "dataset",
  "source_host": "4090",
  "source": "/nvme3/projects/memory_vla/outputs/b1k2026-stage-audit-task040",
  "target_host": "A100",
  "target": "<实际A100 project>/outputs/b1k2026-stage-audit-task040",
  "manifest": "docs/workbench/b1k2026-stages/transfer-manifest.json",
  "resource": "task040-stage-audit"
}
```

按原资源API preview/start（expected_job_id绑定）→校验完成→登记。目标父目录必须经资源管理确认存在，目标独立目录不得已有不同内容。不要绕过管理流程。随后在A100固定native环境用实际 /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json 运行 check_stage_sampling 与 device_audit。receipt 输出到管理员分配的独立目录，文件名 task040.a100.sampling.json。

用新增 install_device_catalog 在A100实际 project/outputs/b1k2026_stage_registry 安装原 registry 和目标 receipt；先preview再--write。--manifest-sha256 使用真实 A100 manifest 文件摘要。A100端该 catalog 是训练 prepare 的实际输入，不可只发布4090。回传时由管理员按真实 receipt 大小/SHA登记独立 A100→4090 配方及manifest；目标为新登记的独立回传目录而不是已存在的catalog。回传后同一 install_device_catalog 命令将receipt安装到4090已有catalog。禁止猜测回传摘要或使用已有4090 receipt 冒充A100。该安装器只写只读预览数据，仍不开放能力。

同步新的训练源码后，按已有独立 stage_worker 的 engineering preflight，实际选末阶段，pause=2、stop=4，完整 checkpoint严格恢复及held-out validation；先验收单卡或当前可用的已支持配方，不改变其它正式实验。原全选与已有作业不动。正式部分训练仍需要新的正式入口和专用接受凭证。

## 4090 物理恢复：新版重放，不强制跨版本序列化相等

新增 semantic_trace：在原动作连续回放的0、每个技能start/end以及最终步采集机器人base pose/关节、固定对象位姿、开门/袋内/吧台/开关及目标袋抓取真值。关闭自动reset以防终止后被替换成初始场景。回放仍不输出restore_verified=true，不将一份向量长度不同当作失败的唯一依据。先在已有 BenchmarkManager 发起 mode=native_scene_action_rebuild，episode=8180，max_actions=3322，明确工程预算；可先选较短的第一技能结束边界观察实际速度和导航。原始动作一律执行，不逐帧注入旧状态。

比对原始8180对应LeRobot 61d状态、三个相机边界图和新轨迹：使用固定上游同一proprio抽取函数，记录坐标/单位/帧对应，检查初始机器人和对象姿态、实际控制频率、抓取、开门、放入、关门、开关顺序及最终官方任务条件。具体容差由实际噪声、控制误差、任务物理尺度给出并记录，不能任意放宽。若旧初始场景重建无法重放成功，定位首个偏离事件；若无法确认原始物理等价，可独立定义并标注为新版重建的诊断场景，须单独验证其原动作余段可完成，不混入正式同源评估。不能用跨版本向量长度差否决所有可能的重建路径，也不能用一次成功回放直接替代快照恢复认证。

只有满足初始语义、动作回放及目标真值证据后，调用现有 stage_states.replay_stage_candidates / certify_replay_state，认证各快照与抓取/控制器稳定性，接入 stage_job 实际单阶段、连续三段、非连续独立诊断。此轮新增代码未在主机实测，不提前启用能力。
