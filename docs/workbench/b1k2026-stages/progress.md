# Task40 阶段工程进展

> 当前动作：远端代码接线已提交，状态仍为PARTIAL；8765此前已上线阶段API，本轮新增生产路径尚未部署。
> 当前计划：`workflow/plan-v003.json`；本轮结果见 [11-final-gates-results.md](11-final-gates-results.md)，08历史结果见 [09-local-integration.md](09-local-integration.md)。
> 原始78ab5c5已包含在main；本次直接main协作，保留其他会话改动，不改旧冻结快照或工作台UI，不启动正式实验。

## 13 本地执行前的远端代码接线

- 3949351：阶段正式训练验收门槛与工程checkpoint held-out结果绑定。
- 13cae03：新版原场景重建、原动作回放、逐阶段快照及物理认证。
- fb30756：真实认证产物发布、native诊断计划、单环境闭环执行。
- 4ed18c3及后续：工作台选择提交、续跑剩余冻结单元、阶段结果与视频归档。
- 本轮只在远端提交源码；JS语法及四个核心选择逻辑断言已检查，新增Python测试、实际GPU/Isaac/浏览器验收未运行。未启动训练、未部署、未修改旧冻结快照或在跑作业。
- 重建诊断与官方public test/旧版物理等价恢复严格区分。当前只支持Task40、held-out源8180、单环境、原任务语言。实际物理容差、逐阶段认证通过情况以本地测量为准。
- 本地接力按 [13-ready-for-local-run.md](13-ready-for-local-run.md)；真实GPU/Isaac接口差异仍可能需要修正。正式阶段训练及诊断均不得绕过验收。

## 10最终关卡

8765和A100实测可连接（services/options/jobs HTTP200、A100 SSH及manifest读取成功）。此前404来自未加载的阶段后端。原systemd HTTP服务已在独立实例/API/浏览器验收后更新；GPU进程PID/start token保持不变。线上八阶段options与本机sampling preview已200，partial预览按未认证能力拒绝。

4090受控恢复预检已终态：`20261130-200005-0d64cb06`证实旧序列化state在post2反序列化报uuid:0；修复同进程fallback生命周期与一次语法错误后，`20261130-200856-512368c1`原场景加载、1个原动作回放成功，native子进程正常退出。工程认证仍failed：新版状态6517项、原记录4951项，初始等价及frame约定未认证，无模型或正式回合。证据及三次job见11报告。

阶段工程训练worker、binding/checkpoint/resume、held-out验证已接入原管理器并通过CPU/native回归；A100缺registry/audit及已登记传输配方，目标设备审计与真实GPU预检未执行。相关2026回归157通过7跳过；native阶段68项中67通过1跳过；额外旧V2回归32通过2因历史protocol文件缺失失败。新工程入口尚未再次部署HTTP或同步A100；不以本机代码测试宣布生产partial能力完成。

## 08历史融合记录

| v002节点 | 状态 | 证据/剩余项 |
| --- | --- | --- |
| inventory 同步与资源核对 | 已完成 | 锁内fetch核对main；8765 services/options/jobs、已登记资源和固定源码只读核对 |
| catalog 真实Task40 catalog发布 | 部分完成 | 本机task040.json与local sampling已发布并登记；线上API404，A100实际manifest不同，未伪造A100审计 |
| native 真实native阶段数据验收 | CPU已完成 | 80个阶段/stride/split组合；全选顺序/分片/RNG相同；真实视频processor、两split两逻辑rank同步/spawn恢复8项一致；GPU严格恢复未执行 |
| simulation 2026状态与八技能物理判据 | 部分完成 | 新版候选状态/恢复认证、原动作区间摘要绑定、八技能物理函数及单测；旧3.7状态到post2真实恢复、导航校准和余段回放未认证 |
| integration 原生产入口融合 | 部分完成 | 冻结binding及全选native归一化；未验收partial、validation和诊断追加不回落full-task；sidecar查询/授权接入；生产dispatch/source/preflight待实测 |
| regression CPU与浏览器回归 | 部分完成 | native阶段58项57通过1缺h5py跳过；相关边界43通过，Node27通过，两组Firefox回归通过；较广回归146通过6跳过1旧DOM替身失败 |
| report 结果与阻塞交付 | 已记录 | 09报告含真实资源、报告摘要、命令及未执行项；代码与报告按显式清单锁内提交main |

08历史轮次没有新科研job ID，未部署或重启8765；后续10轮次的HTTP更新及工程job见上节。CPU数据恢复不等于GPU完整断点恢复，函数测试不等于Isaac物理成功。08历史硬前置见09报告，当前阻塞以11报告为准。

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
