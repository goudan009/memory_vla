# 阶段采样适配器与诊断指标（第三批基础代码）

已核对固定 GR00T upstream ace36d935b376fbf25cd56371e23877b95407c40 的 gr00t/data/dataset/sharded_single_step_dataset.py 和 factory.py。其 sharder 以每条 episode 的有效长度构造逻辑 arange，再随机打散、分片、平衡。现有 ObservationStrideDataset 正是利用该机制。

新增 benchmarks/b1k2026/training/stage_sampling.py 的 StageFilteredDataset：只在显式部分阶段任务语言选择时使用；构建原始 source episode 的有效 anchor 映射，检查真实长度与 registry 一致，调用原生 sharder 后将逻辑索引映射回实际帧。没有修改旧采样器或 worker。保持原生 stats、动作窗口和视频解码逻辑；记录 anchor 摘要、阶段选择、各 episode 数量和总有效窗口。技能语言暂拒绝，待独立核对 processor/prompt 插入。全选必须走原 ObservationStrideDataset，不能走新类。

接线前置：真实 registry/标注对齐完成；训练 manifest 确认为单一 Task40 与已登记 split；preview/start 绑定真实 registry 摘要，worker 重新核验，实际训练 factory 才使用 partial(StageFilteredDataset,stage_registry=...,stage_selection=...,observation_stride=...,sampling_phase=...)；验证、严格续训、源码白名单、preflight、远程部署、rank RNG/游标都需验证。旧 API 仍拒绝 stage_selection，不允许跳过验收。

新增 benchmarks/b1k2026/stages/metrics.py：按 valid/invalid、success/failed/not_reached 分开统计，独立与连续分开；条件成功率只计上一阶段成功的转移；部分阶段绝不记作官方 Q 或全任务成功。仅终态单元传入；运行中的记录不进入。未来实际 runner 必须在失效时保存 invalid 及原因，不当作模型失败。

测试命令：
- python -m unittest discover -s tests -p 'test_b1k2026_stage*.py'
- 在固定 N1.7 native Python 中执行 test_b1k2026_stage_native_sampling.py（无需真实 GPU/视频，非 native 环境会跳过）
- 真数据/多 rank/恢复验收由 Agent 在任务01完成后按总任务书执行。

当前仅新增独立模块，不挂载启动入口、不改现有工作台服务、不改变正在执行的训练。
