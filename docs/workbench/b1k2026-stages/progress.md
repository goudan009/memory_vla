# Task40 阶段工程进展

> 当前动作：08本地融合工程已完成可执行的CPU/native核验及部分接线，状态PARTIAL；实际生产阶段能力尚未验收。
> 计划：`workflow/plan-v002.json`；完整结果与命令见 [09-local-integration.md](09-local-integration.md)。
> 原始78ab5c5已包含在main；本次直接main协作，保留其他会话改动，不改旧冻结快照或工作台UI，不启动正式实验。

| v002节点 | 状态 | 证据/剩余项 |
| --- | --- | --- |
| inventory 同步与资源核对 | 已完成 | 锁内fetch核对main；8765 services/options/jobs、已登记资源和固定源码只读核对 |
| catalog 真实Task40 catalog发布 | 部分完成 | 本机task040.json与local sampling已发布并登记；线上API404，A100实际manifest不同，未伪造A100审计 |
| native 真实native阶段数据验收 | CPU已完成 | 80个阶段/stride/split组合；全选顺序/分片/RNG相同；真实视频processor、两split两逻辑rank同步/spawn恢复8项一致；GPU严格恢复未执行 |
| simulation 2026状态与八技能物理判据 | 部分完成 | 新版候选状态/恢复认证、原动作区间摘要绑定、八技能物理函数及单测；旧3.7状态到post2真实恢复、导航校准和余段回放未认证 |
| integration 原生产入口融合 | 部分完成 | 冻结binding及全选native归一化；未验收partial、validation和诊断追加不回落full-task；sidecar查询/授权接入；生产dispatch/source/preflight待实测 |
| regression CPU与浏览器回归 | 部分完成 | native阶段58项57通过1缺h5py跳过；相关边界43通过，Node27通过，两组Firefox回归通过；较广回归146通过6跳过1旧DOM替身失败 |
| report 结果与阻塞交付 | 已记录 | 09报告含真实资源、报告摘要、命令及未执行项；代码与报告按显式清单锁内提交main |

没有新科研job ID；本次未部署或重启8765。目录发布不等于线上已加载，CPU数据恢复不等于GPU完整断点恢复，函数测试不等于Isaac物理成功。下一步及具体硬前置见09报告。

## 阶段01历史记录

> 当前动作：真实数据审计、CPU回归和报告已完成，代码与报告按本次明确文件清单提交main。
> 完成量：200/200 annotation、647555/647555帧、600/600 RGB范围、200/200 HDF5动作精确对应；5条边界画面已查看。
> 机器：server-4090；Agent Session：当前Codex会话（未提供session ID，不推测）。
> 代码版本：合并e0274ae后的main；最终源码commit以Git记录为准。
> 配置：既有Task40 180/20 split，固定revision见01-data-audit.md；不启动训练/评估，无新job ID。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 资源与固定版本核对 | 已完成 | 8765三设备只读查询、复用已有raw HDF5，不下载 |
| 真实标注与语义对齐 | 已完成 | 8语义位置、1597/1600映射，3条对象冲突保留；938间隙不填补 |
| HDF5与Behavior-Skill调查 | 已完成 | 200动作摘要精确匹配，旧物理状态未认证；Behavior-Skill缺根许可证、旧API不兼容 |
| 帧与边界核验 | 已完成 | 全量索引/时钟/视频范围及固定文件摘要验证；5条三相机边界抽查 |
| 审计交付 | 已完成 | 源码/测试/报告留Git；真实registry/证据登记为resource:1ca640f81c817eba8e32，未提交大数据 |

下一步由02/03分别执行阶段采样适配与2026状态验证；本次没有开放部分阶段启动，没有更改已有作业或UI。
