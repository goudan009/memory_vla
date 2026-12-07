# B1K2026 / V0 / V00

2026-12-06 14:31 v100完成：Train021正式20k与完整状态/SHA已核实，最终同十态10有效/0成功/10阶段超时/0 invalid。六job统一1组/10回合/10视频，十视频真实Range206/解码0，待人工核查。与V0.1同20k成功计数同为0/10，不据此解释行为或因果。GPU2:5585专用PID3216525已正式停止、宿主退出/端口111/显存释放确认；两4090无本批活动作业，无新训练或Agent。回执workflow/receipt-v100.json；完整视频清单workflow/paired-tenstate-v100-report.md。Git只读未提交，本次任务完成。

2026-12-06 v100：接续已授权Train021最终20k同十态严格配对；训练complete/20000、双rank退出，完整模型/Adam/scheduler/RNG/游标正式发布，SHA467be1717142b4b468fe85065c1146022a6c839565f74e5f222e34deeb93c6a2。科研rg-v00-stage/rg-v00-paired-v01；GPU2:5585原生无geometry推理，双4090分波双环境，尾两态保留原seed42单环境。去重无20k评估；计划workflow/plan-v100.json，显式逻辑批次train021-20k-tenstate-v100.json；10态终局/视频206与解码后关闭专用服务，不重复12k，无新训练/Agent/代码改动。Git只读未提交。

2026-12-06 10:18 v099完成：Train02112k同十态10有效/0成功/0无效，均阶段超时，与V0.1同12k成功计数同为0/10。六job显式合并一组/10回合/10视频complete；十MP4均HTTP206/全片decode0，待人工核查。专用5585已正式停止，PID2788024退出/端口111/GPU2 used32MiB。Train021原GPU0/1仍running/16069步。20k未发布、无评估job、未提交或排队；沿原授权完整发布后先去重再接续。详见workflow/receipt-v099.json与paired-tenstate-v099-report.md。

2026-12-06 v099：科研/rg-v00-stage/rg-v00-paired-v01。用户09:24批准Train02112k同十态闭环，对照V0.1同12k；GPU2原生推理、双4090分波双环境，尾两态保留原seed42单环境。锁SHA02dec2b7a4641406ed5ad67f7a5db42f14527ec8c339f7a3b123318b310e25b4，原认证起点/语言/预算/TE on RTC off/官方FOV不变。10有效终局、视频206/解码、统一逻辑组后关闭专用推理；20k完整且无其他调度才接续。计划workflow/plan-v099.json；GPU0/1原训练不变，无新训练/Agent/代码改动。

2026-12-06 v098完成：Train021原生V0.0 4k和6k各十态均10有效0成功0 invalid，与同6k V0.1成功数均0/10；客观结果及20视频见workflow/paired-tenstate-v098-report.md，待人工核查。两批显式独立逻辑组，原job/来源/seed保留；专用5585均正式关闭，PID/端口/GPU释放核验。Train021原GPU0/1保持running，06:59为8974/20000。无新增训练、Agent或代码改动。

2026-12-06 v098：用户明确批准Train021 4k同十态早期闭环，6k完整且无重复后优先接续。原十态state_ref/seed/budget/任务语言/TE on RTC off/官方FOV完全配对；原生V0.0无几何，GPU2推理、双4090分波各双环境，尾两态原seed42各单环境。不动GPU0/1 Train021训练；十视频与显式逻辑组、客观终局及关闭专用服务为验收。主题rg-v00-stage/方案rg-v00-paired-v01，workflow/plan-v098.json。无新训练/Agent/架构改动。

## 2026-12-06 v096：第二盘迁移与严格配对基线

用户今晚明确授权现有工程会话 `d2471469-9fd5-4b0c-a533-52af65e92d33`
完成存储与入口，不启动新 Agent。原科研会话独立负责 v095 V0.1 20k 十态；
不重复评估、不改其不可变快照或 GPU2:5585 服务。

验证目标：实测第二盘 `/nvme2`（`/dev/nvme2n1p1`）并安全迁移本人已结束
Train004/005 的六份 2k/4k/6k checkpoint；逐文件 SHA256/大小、完整恢复试拷、
原子发布及索引读验证后清源，目标释放至少110GiB。保留全部唯一副本、
原始数据/录像/记录、V0.1 12k/20k 与008热权重。

科研对照：通用N1.7，180/20 split、seed42、原生采样、2×8×4=64、
恒定LR1e-5/warmup0、20k、4/6/12/20k完整保存，唯一移除V0.1 geometry/adapter。
使用受保护分配器实际返回的训练身份，同身份真实2→4步恢复预检和held-out验证，
通过后才正式启动。GPU0/1实测无其他消费者时使用用户已授权双卡；否则等2/3。
正式启动须记录真实PID/首步/吞吐/ETA和现有supervisor。

计划：`workflow/plan-v096.json`；工程凭证：`outputs/storage-baseline-v096/`。
基线研究主题 `rg-v00-stage`，方案 `rg-v00-paired-v01`。
验收必须基于真实产物；不保证六小时跑完20k。共享`.git`只读，计划尚不能提交。

## 2026-12-05 v088：实际inputs通过，继续真实模型工程验收

用户明确授权接续d10986a043eac7f21d6d5cdc5dcb7153289d483e；具体工程栈后在隔离源码最小修复并实际重试，不改网络/动作/真实校准/20k科研配方。工程rg-eng-eval/rg-eng-stage，计划workflow/plan-v088.json。云端validate文件blob8bd8f72edc1fd42bd64b43af6f9563e5b08d0af6已核验；Albumentations1.4.18缓存image callback补充修复只在/tmp/memory-vla-v087-c3d2300-pQ6sIJ。真实inputs a02 exit0/native encoding严格相等，三视图各64 token/64有效射线，8训练姿态FK通过。02:18 GPU3真实model a04 exit0/passed：BF16零残差全积分及物理解码严格相等、两次真实梯度更新、保存全部权重和dtype一致、重载最终动作及物理解码严格相等/max_abs=0；确定性仅工程验收，不放宽比较或改变正式配方。PID3655157已退出、GPU3释放。正式V0.1入口仍缺，不冒称已训；GPU0其他用户进程保持，GPU0/1不使用。历史发布批次K仍未证实，不将当前profile实测当作历史证明。完整证据workflow/geometry-acceptance-v088.md/json。

## 2026-12-05 v087：离线加载修复接续真实验收

用户授权固定cloud c3d2300a505c9acce128d1275fbfaf156e9e8e8b，隔离同步离线HF cache解析/overlay两文件，复用v083正式包执行inputs→GPU3 model。原V0.1同008split/配方/effective batch64/20k及4/6/12/20k保存授权保持；四卡仅在全卡归属授权且无他人作业时使用，否则2/3。当前GPU0有他人PID2438073，不使用0/1。云端负责新代码与合法身份，不本地改架构/伪造K/绕门禁。实际13项CPU通过，离线加载成功；inputs真实重跑失败于Albumentations1.4.18 ReplayCompose无set_random_seed，model/训练未启动。详见workflow/geometry-acceptance-v087.md/json，Dot可接续。

## 2026-12-04 v086：新版V0.1真实验收及通过后20k授权

用户明确授权固定main `e3910b9509a8baa9c405daa2f1fec3de16094a08` 的隔离回归、安全部署、v083真实几何包正式artifact传输及空闲A100 GPU3真实验收。工程rg-eng-eval/rg-eng-stage；通过真实assets/inputs/model及合法新方法入口后直接执行已批准科研对照：原通用预训练基座、008同180/20抓袋split/配方、有效batch64、总20k、保留4/6/12/20k，不从008/009权重续训。此授权覆盖旧文档的“不启动V0.1”限制，但不授权本地设计网络、编造几何或绕身份/验收门禁。单Agent，其他GPU/他人任务保持；00820k十态已结束，不重跑。

本轮实际回执：[workflow/geometry-acceptance-v086.md](workflow/geometry-acceptance-v086.md)。工程同步/测试/正式传输已完成；inputs真实执行失败，历史训练K及V0.1正式身份仍缺，故model/正式训练尚未执行。云端负责所列代码/身份缺口，Dot可沿同一计划接手。

## 2026-12-04 v085：00820k十态配对正式切换授权

用户明确允许在确认无消费者后正式停止旧12k5583、同步共享源码并启动20k独立推理；十态/seed/预算/原语言/TE on RTC off不变，两4090各双环境按互不重叠来源分批，逻辑批次train008-20k-tenstate-v085。科研rg-v00-stage/rg-v00-stage-bag。评估完成且无其他消费者时正式关闭本批专用推理，其他共享消费者活跃则保留并说明。实际状态另记progress/receipt，不改网络或工作台、不启动V0.1、不干预暂停20k训练/他人设备。

## 2026-12-04 v083：有界真实几何采集已执行

用户授权固定34a48873239d9b70436c36c40eb0a4a98199e022，工程rg-eng-eval/rg-eng-stage；本地仅合入几何采集路由、保留heldout_exact/多来源扩展，安全重载管理进程一次。实际job20261204-160551-562a6539已complete，两独立native进程均exit0、0控制动作；真实四数组NPZ、三相机224/720/480 K、robot-only USD、22关节/controller映射已产出。新增2测试及本地7tests/6subtests通过，复用v08218项凭证。真实assets passed、三条同源train数据FK/轴约定通过；完整inputs/model未执行，缺本次产物/隔离验收代码到A100的正式传输配方，历史训练K仍未证实。无正式训练、无共享远端部署修改。完整事实、哈希与Dot接续缺口见[workflow/geometry-acceptance-v083.md](workflow/geometry-acceptance-v083.md)。008/PID2070782/20k停止与5583/PID206403保持。

## 2026-12-04 v082：8f461917新版几何隔离验收

类别工程，rg-eng-eval/rg-eng-stage。用户授权在全新非运行目录逐级CPU、overlay、真实assets/inputs；仅inputs通过且明确空闲A100才模型短测，不部署/正式训练，不改变00820k停止或5583。固定8f461917的15文件blob核验通过，CPU18项通过（实际系统CPU解释器；文档原生venv缺pytest），overlay物化10文件。现有认证恢复API无动作前原生四数组NPZ/相机K导出，未改工作台或旁路提交；真实assets/inputs/model未执行，实际K/grid/token/rays/FK误差未知。详细证据见workflow/geometry-acceptance-v082.md及json；plan-v082，不重复旧revision或闭环。

## 2026-12-04 v080：20k十态待办与14k中间读数

用户授权现有8765接口非重复闭环：008实际20k完整保存停止照旧；20k沿12k相同十个已认证held-out物理起点/seed做正式配对。现自动依赖仅单来源，故不登记错误重复协议，20k实体权重发布后走原launch入口。14k无已有评估，新增一次独立中间读数，先两4090各双环境、四个不重叠来源；A100 GPU2独立5584，保留5583及GPU3训练。未提交的其余来源只记待办，不称排队；视频待人工核查。计划v080，归属rg-v00-stage/rg-v00-stage-bag，不改网络、工作台或他人任务。

## 2026-12-04 v079：严格恢复+现有未来步停止

用户明确修正v078执行方式：保留原24k配方预算，标准同run严格resume不传steps，worker启动后通过标准stop step20000保证实际累计20k完整保存。冻结plan.stop_control=optimizer-step-v1已核实，禁止为此新增预算接口/改recipe/worker。此授权覆盖v078“必须先修改内部预算才能恢复”的限制。旧六部件不训，新结构仍待云端真实输入/合法入口；不重跑6/6测试或8000validation拒绝。

## 2026-12-04 最新授权：两组累计20k（v078）

用户覆盖旧暂停不续/24k/候选6k：008同run完整恢复至累计20k，GPU3，LR1e-5/Batch64/Adam/RNG/cursor保持；新版kinematic候选GPU2，云端负责网络/接入，真实模型验收和合法入口通过后才正式20k。保留5583，独立train-seen8000–8002不得混validation，不重复十态。单Agent，不动A1000/1、Ada和他人作业，不重启。

类别工程及后续已批准科研；主题rg-v00-stage / rg-v00-stage-bag。真实回执/云端缺口见[workflow/cloud-handoff-v078.md](workflow/cloud-handoff-v078.md)。不修改本地网络/训练实现或活动快照，不绕预算/validation门禁。

## 2026-12-04 09:50 4090重启授权执行回执

用户已取消V0.1六部件候选训练，暂停真实模型测试。执行前确认重启目标为`server-4090`；远端`gpuserver`的008训练PID1813669/PPID1与GPU2推理PID206403独立运行，GPU2无本次测试遗留进程，未触碰。已知4090 PID1493945为另一teleop任务，未单独停止。

先在沙箱直接执行`sudo -n systemctl reboot`，因no-new-privileges退出1；再在既有宿主用户systemd入口确认hostname后执行一次同命令，退出1、`sudo: 需要密码`，boot_id仍为`e613bc72-abc7-428d-9b20-d378fe4fea2b`，因此**没有重启成功**。未改驱动包、权限或密码，未kill其他任务。需具备sudo权限的管理员在server-4090维护窗口执行`sudo systemctl reboot`，之后再核验两卡、8765及远端008。

## 2026-12-04 09:33 4090宿主故障优先（plan v076）

用户明确本地仅做必要运行验证、网络代码交云端。已从宿主systemd用户服务环境确认06:28–06:31自动升级后NVIDIA版本不匹配：内存580.178.04、磁盘模块/NVML580.196.07，nvidia-smi退出18。与沙箱缺设备分开记录；未修复驱动、未重启宿主/8765、未停止另一teleop任务。恢复条件为宿主query退出0且8765返回两卡真实显存，再通过既有短仿真入口核验。管理员需先协调维护窗口；当前train-seen和24k新评估未启动，远端008/5583继续。详见 `workflow/plan-v076.json` 与 `workflow/4090-host-diagnosis-20261204.md`。

## 2026-12-04 自动科研续接（plan v075）

本日授权主线：对008/12k eval003–008十个不同held-out抓袋物理状态作同一逻辑汇总并轻量核对首次接近；随后尝试2–3个真实008训练split的独立train-seen认证/评估；资源足够时同run、同配方由12k追加到24k，保留18k/24k完整检查点。保持009已完成40k且不自动评估；不复跑Radio/π0.5，不改模型架构，不新增Agent或调度系统。

截至08:50，v075实际结果为：十态全部有效、1成功/9阶段超时，0无效；首次接近记录不是成功判据，成功8187本身也有约12cm的EEF原点到袋对象原点距离，且缺逐步示教EEF/接触点轨迹，不能把固定几何偏移当定位误差，不能得出首个模型-示教偏离时刻/幅度或是否主动纠偏。新鲜工作台客户端读取原六批次均complete，确认统计修复正确；4项针对性CPU测试通过。已运行同一Train008追加阶段：A100 GPU3 PID1813669，实测12244/24000、实际LR1e-5、有效Batch64、samples783616；保存18k/24k，原优化器/RNG/采样游标恢复依据见`workflow/plan-v075.json`与`workflow/train008-24k-v075.json`。

train-seen候选8000/8001/8002来自真实train split，原始HDF5存在、SHA及抓袋边界已记录于`workflow/train008-train-seen-v075.json`。但现有正式精确捕获/认证入口仍限制validation；4090本地GPU查询exit18且执行会话无设备节点，当前不能合规完成物理认证。未修改validation门禁、未提交或声称train-seen回合。24k的十来源评估仅作workflow预注册：现有自动stage worker每环境单source，不具备十source同批调度；未登记错误重复任务。

## 2026-12-04 04:51：8191/8192认证通过并并行评估（plan v074）

对账确认此前8187采集/认证（`20261204-022116-16667aad`、`20261204-023859-73068e34`）与8190采集/认证（`20261204-021058-8b13ee06`、`20261204-023326-1f6f3dc2`）均complete且原动作/阶段认证passed；两来源已经在eval006各完成一条模型回合（8187成功、8190有效失败），不重跑。8183也已有eval005，不重跑；8189认证`20261204-030811-1e7e3203`失败，不能用作新起点。

8191采集`20261204-033726-724a51e1`及8192采集`20261204-034625-055d0358`已complete；新鲜认证`20261204-041205-0ce212ff`与`20261204-041206-3740305e`均complete/passed，bundle SHA分别为`b692b97a3ce52cf25de68a1fab05746784ca9381ce3f676634b25f847ab8bd50`、`0f2ea8791912fa21df7f31fcb228f1ce38f16088b146e4c2bc288e458c12ee82`。来源仍标记为本地审计validation，官方远端同字节身份未验证。

科研评估实际提交`0b59d83ecee1`（eval008，Train008/step012000，checkpoint SHA`9ee7c3409820916d3594422fd1b97ab8fd3e3559e40c60bc1a5e8fdabf744e3c`），4090 GPU0双环境、A100 GPU2现成推理`172.28.62.17:5583`/PID206403，健康检查HTTP200。env01为8191/instance11/seed42/阶段预算858步，env02为8192/instance12/seed43/预算616步；原Task40语言、TE on/RTC off。04:51实测两env均已连通服务并写入轨迹：控制tick约422/858与404/616，工作台job仍running，`evaluation.json` metrics尚为null，尚无终态有效/成功数。两段视频正在生成，预期路径分别为`eval008/env01/videos/env01-ep8191-f1332-f1761-r001-a01.mp4`、`eval008/env02/videos/env02-ep8192-f1207-f1515-r001-a01.mp4`；文件仍在增长，暂不作结果判定。已有9个不同held-out起点完成回合；本批至少一条有效后达到10个，若一条无效则保留另一条，若两条均无效再从新的不同validation起点补做，不重跑旧态。

04:51资源核验：4090 GPU0约29228/49140MiB，两个评估进程PID719813/719807；GPU1有未归属进程PID1493945（约6188MiB、利用率约46%），不触碰、不叠加新仿真。A100 GPU2:5583服务保持健康；Train009 correction001已由工作台读为complete/40000、worker_alive=false，未重启或改动，GPU3不需续训。本批优先保持现有双环境完整执行；视频完成后先给用户看客观逐回合数据，不自行作行为定性。

### 2026-12-04 05:05 v074终态

eval008 `0b59d83ecee1` complete/returncode 0；8191、8192各1个有效回合（858/616控制步），两回合均stage_timeout。连同eval003–007，本专项已达10个不同validation物理来源、10有效、1成功/9失败、0无效；同权重SHA与语言/TE/RTC设置不变。10条源bundle均通过对应原动作认证。逐回合初始袋base相对位姿、最近/闭爪点、精确视频入口与核验定义见[结果表](workflow/grasp-results-v071.md)。所有视频artifact Range读取HTTP206；待用户逐段人工核查。

05:03工作台无活动B1K评估；A100 GPU2 `5583`/PID206403仍ready。4090 GPU0空闲，GPU1保留未归属占用，不追加同状态或超出已批准10态目标的重复评估。由于现有合法stage bundle/认证门禁仅接受validation split，未执行train-seen诊断，不绕过门禁。

## 2026-12-04 并行补充held-out抓袋起点（plan v073）

沿用Train008/step012000原权重与抓袋配置。v072之后按实际工作台回执，已评估9个不同held-out物理起点；8185是第九态，eval007完成1有效/0成功/0无效、1102控制步、stage_timeout。原来固定8180的重复回合仍只计一个起点。当前新增来源8191在4090 GPU1采集中、8192在GPU0采集中，均为本地审计validation来源；须先完成原生快照检查及原动作物理认证，采集本身不计模型成绩。

本计划优先并行使用两张4090做采集/认证，008推理复用A100 GPU2:5583；保持009 correction001在A100 GPU3原样训练，不触碰其他卡、Ada或其他用户作业。8191/8192若认证通过，将在同一12k checkpoint、原任务语言、TE on/RTC off下，各做一次不同真实物理起点模型评估；认证失败保留原记录并继续下一不同validation来源，不能重复已评来源补数。所有回合结果先给客观指标和录像入口，等待用户复核视频后再作行为解释。

8191采集job `20261204-033726-724a51e1`（GPU1，worker PID 688666）仍running；8192采集job `20261204-034625-055d0358`（GPU0，worker PID 693392）已由正式preview/start提交并running。8191原HDF SHA `3b2971d61bcc20a4c4bd67c178dd344ec1d86cd1bc2cc331927a919c77889a18`，instance 292，边界1332–1761；8192原HDF SHA `ca14c426311a4b9e901756607ab992976869c05d32f3bd0b6e2361701e8db8f6`，instance 293，边界1207–1515。两者的官方远端同字节身份未核实，按本地审计validation来源报告。

## 2026-12-04 接续完成十态（plan v072）

继续同00812k/原语言/TE on RTC off/A100GPU2:5583，目标至少10个不同有效held-out物理初态各1次。既有5态模型结果保留；8183已认证待评，8190完整采集通过后短认证，8187继续采集认证，之后8185/8189等真实来源接续，不重复固定快照凑数。每态保留原动作成功正对照、初始相对位姿、实际闭爪/最近/终止右EEF偏差及完整视频，结果先客观交付待人工视频核查。两4090采集/认证/评估，模型优先双环境；保持009 GPU3原进程，不新增训练/Agent/巡检/调度器。

若至少10个held-out普遍失败，用户允许优先用现成合法恢复入口对2–3个008训练split起点做同权重train-seen可学性对照，严格非泛化且须原动作成功认证。目前snapshot_requests.requests显式要求split=validation，stage_bundle.load_bundle也核验validation；没有已认证训练态或支持train-seen的独立入口。故只记录建议/缺口，不放宽正式门禁，不另造复杂恢复框架，不把held-out失败直接归因为训练不足。

## 2026-12-04 两4090多起点及横向诊断（plan v071）

用户授权立即推进：00812k/A100GPU2:5583，两4090仅仿真且模型评估每卡双环境；009 GPU3训练保持。A组复用8180/8182/8188已有结果，先8186短认证，再新增真实validation起点，累计目标10态各1回合，不重复状态凑数。B组优先现有合法袋子横向位姿入口，固定其他条件，base +y左方向0/±5/±10cm；须稳定/支撑/无穿模/正对照，无现成入口则明确未启动，不扩工程。工程只限阶段恢复及状态统计。回合保存完整视频与逐步数据，报告真实有效闭爪/末次抓取闭爪的EEF或已核实TCP到袋原点signed xyz/欧氏距离，分清最近/终止位置和未闭爪；先客观数据与视频供用户核查。计划v071，不新训或改009，不增加Agent/巡检/调度器。

实际：8186/8181/8183原动作短认证分别435/289/269步成功，连同旧三态共6个合格起点。新科研评估 **9f72e33fe849 / eval004 / GPU1双环境**（wrapper634007，worker634009/634010）分别8181/8186各1回合，seed42/43，共用A100GPU2:5583/PID206403；启动前42321MiB空余。GPU0接续8190精确采集 **20261204-021058-8b13ee06 / PID638820**；其后仍需短认证。8185/8187/8189未启动，累计10态尚未完成。B组无现成合法横移入口，未启动、未私改快照。新模型仍在初始化，不宣称已完成；最终客观位置和视频补入[持续结果报告](workflow/grasp-results-v071.md)。

## 2026-12-03 23:08：008不同held-out起点正式执行（plan v070）

复用8180已有认证；新增8182/8188以官方DataPlayback初始化、直接恢复已有HDF抓袋边界，并在正常动力学下通过独立恢复、稳定性、前置条件及原动作成功认证。两个新来源均是本地审计validation，远端官方同字节身份未核实，不能冒称训练起点或官方多实例成绩。现有不同合格起点数3，不是新跑3回合，更不是10实例。

科研模型评估已正式提交 `814293ae6092`，Train008/step012000/eval/task040/eval003，4090 GPU1双环境分别8182/8188各1回合，seed42/43；原12k SHA、原Task40语言、TE on/RTC off，A100 GPU2:5583现成服务。先提供视频与客观记录待人工核查，不自行定性。空闲4090 GPU0已启动8186精确边界工程采集 `20261203-230934-76eb3bc0`，尚未认证、不计模型结果；之后仍需认证再补不同起点，目标10尚未完成。保留009 GPU3原训练，40k评估人工决定。标签数值检查已完成，完整服务标签注入物理闭环尚未覆盖；Radio实际150k训练prompt身份未证实，不追加重复回合。

## 2026-12-03 固定示教抓袋专项（plan v068）

用户明确批准优先Train00812k抓袋（task040_1967bff4ce71，非place-in），从5个训练示教精确起点各2回合验证；若现成训练快照不足，先小批可确认起点；只有held-out则先小固定未见状态对照并如实标记。当前仅有验证8180认证快照，先2环境各2回合，seed142–145；不冒充训练集，不重复原seed42–51。已认证原始动作回放446步成功证据复用，不计模型分母。真实来源详见[provenance](workflow/train008-fixed-provenance-v068.json)。

同12kSHA、原任务语言、TE on/RTC off；4090GPU1双环境，A100GPU2独立5583推理与0095582共存，保护GPU0评估和GPU3训练。不新增训练。只增加读仿真真值的末端相对袋子3D误差/首次接近与首次实际闭爪事件，保存现有动作、q、物体pose、视频。原恢复和成功判据不改。没有合法干预入口时±2cm另批待办，不改快照/任务。

## 2026-12-03 17:00：原生结果与资源优化（plan v067）

用户批准以真实科研结果和资源优化为主，单Agent、不新增训练/调度系统。沿用V0.0、同checkpoint SHA与完整任务10有效/seed42–51，4090单卡双环境5+5，A100仅GPU2/3推理。匹配服务优先，其余无训练卡优先，必要时训练共卡且保护吞吐；禁止触碰其他GPU/用户任务。依据[计划v067](workflow/plan-v067.json)、[原生逐批报告](workflow/evaluation-results-20261203-v067.md)和progress验收。

25k推理共GPU3实测吞吐下降约29%，因此正式暂停并迁至GPU2:5582，再续跑同job9fa746a2d250/同输出，不新增批次，原seed42/43及实例301/302、10有效预算保留。009训练不重启/改参。30k保持原自动依赖，继承空卡优先；40k人工结合25/30k结果决定。00612k与6k均开门0/10、暂无中点趋势价值，本次不强补9k；不重复Radio失败语言对照，不为占卡扩展实验。

## 2026-12-03 16:27：009自动评估人工审核恢复（plan v066）

用户明确授权最小修复旧review依赖；工程归属rg-eng-eval/rg-eng-lifecycle，科研评估仍归属rg-v00-lr/rg-v00-lr-009-low，不另建训练或评估身份。现有依赖管理器增加`POST /api/training/auto-evaluation/recover`，先preview后confirm，保存请求幂等标识、审核原因、原配置及失败item历史，核对同一运行训练的原20k parent/manifest/recipe SHA；已有活动/完成/未知提交不重发。仅显式修改资源优先顺序与双环境要求，科学协议不改。

已实际部署并经正式API恢复原计划`b12f4dfc81796727de622570`：25k原item恢复waiting_checkpoint，新增30k waiting_checkpoint，40k manual_gate/review，等待25k/30k结果人工决定，不自动评估40k。各获准点完整任务10有效、seed42、4090单卡双环境5+5，A100 GPU2优先、GPU3安全共卡备选；资源不足等待，不降为单环境。原失败“训练已结束，但未发现完整发布的该步权重”保存在recovery_history，不直接编辑持久状态文件。

16:28核验：009 PID3909103仍running/24813，lr_used1e-5，尚无25k完整权重或评估job ID；006 eaebd419d542与Radio6c6e74ee73ef原PID及双环境均保持running，A1005580/5582原服务ready。CPU针对性58项通过；仅HTTP管理进程一次干净局部重载，未停止GPU worker。详见progress及[plan-v066.json](workflow/plan-v066.json)。当前.git只读，文件已保存但未提交。

## 2026-12-03 16:05后执行授权（plan v065，接续v064）

用户明确要求继续实际实验：优先保留006 correction00112k的既有双环境评估，Radio使用A100独立推理和正确任务语言在4090GPU1双环境跑1+1有效，009原20k低LR纠正训练保持40k目标与25k优先完整任务10有效。0069k仅在无更重要评估占卡且可解释6k→9k→12k趋势时补10有效；不打断12k或00925k。30k40k按25k及后续结果决定，不盲目追加回合。新增推理优先A100GPU2，GPU3共卡备选，4090仅仿真；保护A100GPU0/1、Ada和其他用户，不改权限，不新增Agent/调度系统，不重启工作台。

16:14实际回执：006 eaebd419d542双环境继续，6有效/0成功/0无效、剩4；Radio新job6c6e74ee73ef双环境已启动，A100GPU2:5582/PID82063推理ready，4090GPU1两个独立worker、seed42/43→实际301/302，预算总2有效，暂无成绩。旧5581经工作台停止并回读stopped，旧1回合timeout结果保留。Radio新文本为“Turn on the radio receiver that's on the table in the living room.”，相对旧official_default通用文本属于语言条件变更。

00925k依赖仍review；本轮通过正式API尝试登记25k/30k/40k得到400“该训练已有自动评估计划；不能静默覆盖”。现有API只有register/cancel，无重新启用review、扩展步骤或条件审阅入口；因此未恢复自动触发、30k40k未实际登记，不能声称已排队。保持原依赖证据，完整25k发布后需已有preview/start手动执行；如需修复，应为原API增加显式预览/确认的review重新启用与步骤扩展，保留旧item和提交身份，不改存储文件或重启当前工作台绕过。实时证据见progress v065。

## 2026-12-03 13:35推理排布调整授权（plan v064，接续v063）

用户明确调整：4090仅仿真，所有本轮新增GR00T推理使用A100 GPU2/3，可与训练共卡。0069k优先GPU2推理→4090GPU0双环境认证开门10有效，GPU3备用；原9k已在A100完整发布，不再需要向4090传输权重。科学协议、权重身份与6k对照seed42–51不变，训练禁止停止/重启/改参/迁移，A100 GPU0/1及Ada和其他用户均保护。

Radio先核对3c3f2993f3df与本地5581真实状态；优先GPU3加载同SHA官方150k并确认健康、远端连通，再使用既有安全pause/resume换端点或新配对入口。已完成有效回合保留；中断回合保留记录并按原seed/instance重跑，不混合不同服务，不自动扩10。无依赖后由工作台停止本地推理。共卡前记录训练最近步耗时/显存峰值、核对实时进程及推理>=8GiB空余和峰值余量；健康及真实请求后核对延迟、训练吞吐，持续下降约15%以上或OOM优先停新增推理，保留训练。具体依赖与验收见[plan-v064.json](workflow/plan-v064.json)。

13:35–13:38本会话网络权限再度受限，8765为connect EPERM，SSH为socket Operation not permitted，不能自行恢复；最新本地回执有Radio已连接策略的日志但无完成指标，当前进程/训练/GPU无法核验，尚未提交切换或006新作业。仅在访问恢复后按真实jobs去重执行，不盲重试。v064本地已保存，Git只读未提交。

## 2026-12-03 13:16补充授权（plan v063，接续v062）

单一执行Agent，用户已确认两张4090用于评估。优先006/correction001完整9k独立开门10有效回合，复用6k认证阶段、原任务语言、实例0及seed42–51、TE on/RTC off，优先4090 GPU0双环境；推理加载后实测空余>=32GiB才双环境，否则单环境或串行。远端9k路径为`train006/continuations/correction001/step009000/checkpoint`，完整性、SHA及有无等价评估仍须工作台实时核验，不直接采用用户快照当本会话实测。

Radio当前官方150k使用既有原生入口先1–2有效实例，优先4090 GPU1，尽量配对现有job90cd38c19337的实例/seed/动作执行。**不再要求等价配对11月4日旧配置**；语言或执行配置不能严格一致时标记独立原生验证，不因历史缺失阻塞006。全部正式作业归属既有工作台，先preview后start，核对真实job/PID/端口/日志；不新增框架、调度系统、Agent或轮询脚本，不等待长评估结束。

保护A100 GPU2的006和GPU3的009训练，不重启、不改参、不占用其他用户GPU0/1或Ada。006 12k依赖a26530feda318aa7ba7148c4与009 25k手动待办b12f4dfc81796727de622570保留；9k不替代12k，已有结果不重复跑。访问故障已于13:25权限恢复后解除，提交与实时限制见progress v063；下方v062的Radio历史配对限制已被本次用户指令替代。

13:33执行回执：Radio原生验证已由工作台启动job3c3f2993f3df，4090 GPU1、推理5581/PID121089、评估PID121579/121583，单环境1回合seed42→实例301，尚未产生有效回合结果。0069k完整性和无等价结果已核实，但4090无副本且既有固定传输配方缺失，因此未启动；待合规资源入口就绪后继续本计划。实时状态及证据见progress最新v063条目；不将预览或待办冒充已启动。

## 2026-12-03 白天基线收敛（plan v062，接续v061）

本轮用户明确授权实际训练与评估，旧夜间截止时间不适用。单一执行Agent；仅A100 GPU2/3与4090，保护A100 GPU0/1、其他用户进程及Ada现有作业。类别科研，主题「基线与学习率」rg-v00-lr，方案「原20k低学习率纠正」rg-v00-lr-009-low；阶段结果复用rg-v00-stage，Radio链路核对属于工程rg-eng-eval/rg-eng-lifecycle。

保留006/correction001现有GPU2训练，完整12k后认证开门阶段、原任务语言、TE on/RTC off、seed42–51、10有效回合。009/correction001从原009/step020000完整状态（SHA2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8）继续，禁止用错误append001；LR1e-5恒定、warmup0、有效Batch64，GPU3单卡micro8×accum8，目标40k、保存25k/30k/40k。保留Adam及两条原rank采样流，采用已有elastic-cursor-v1和parent-rank-modulo RNG；明确2→1弹性恢复，不冒称同拓扑严格续训。首次恢复因CUDA RNG列表格式在首步前失败，只允许一次定向修复重试，并保留错误与源码证据。

25k优先完整任务10有效回合；30k/40k按结果决定，25k与30k均无改善则建议停止追加。七批既有阶段结果不重复评估；Radio先核对11月4日成功的精确配置，无法等价配对则记录差异，不堆10回合。验收为真实job/PID/GPU/来源/LR/步数/游标及依赖登记，不等待长任务终态。实时事实及未执行事项见[progress.md](progress.md)、[本轮执行回执](workflow/daytime-20261203.md)。下方旧append001描述仅保留历史，不是当前LR授权。

## Train009 additive continuation (2026-12-02, plan v056)

用户明确要求把正式 Train009 从累计 20000 追加到 40000 步。严格“续跑训练”只对暂停作业开放；本次沿同一 run 使用追加训练入口，保留 step020000 完整 checkpoint、Adam/RNG/采样游标，不创建 Train010。锁定阶段配置：双 A100 GPU0/1、microbatch8、accumulation4、有效 Batch64、LR1e-4、Cosine、warmup5%、seed42、每5000累计步保存。追加 preview 已通过并实际提交 `b1k2026__v0__v00__train009__append001`；当前首个实时快照约 step20045/40000，终态 checkpoint 与报告待归档。详见 [workflow/plan-v056.json](workflow/plan-v056.json) 和 [progress.md](progress.md) 的 Plan v056。

## Official Radio baseline path (2026-12-02, plan v054)

The official GR00T N1.7 150000-step weights are archived under train_official/step150000 as a continuation-friendly lineage. Runtime inference remains model_role=official; no Train010 or fabricated local training run is created. Task000 evaluations resolve under this lineage at eval/task000/evalNNN so later continuation training and result lookup use the same official step identity.

The A100 Workbench registration resolves the published checkpoint at `/nvme3/projects/memory_vla/outputs/official-radio-checkpoint/turning_on_radio_GR00T-checkpoint-150000` (SHA256 `cd97a22ff74bd91838350e18fe94b48e1902d407f1256f5d48eb20befe277dc3`). In the B1K-2026 inference page it is the first `官方 Radio 权重` option, with `model_role=official`, Task0, and `version=V_0_0`; no inference or evaluation was started by this configuration step.

## 抓袋专项执行补充（2026-12-01，plan v050）

用户明确指定沿用train008、A100 GPU0并关闭其推理。旧train008/preflight001仅为无checkpoint的性能工程记录，已通过工作台受保护清理永久删除，审计回执保留；新配方预检使用同一科研预留号下的preflight002，避免覆盖历史身份。随机种子继承实际train007的42，无须额外审批。正式科研身份b1k2026__v0__v00__train008，GPU UUID GPU-182f3808-2eaa-8d68-36cf-47cc6a008d70；单卡micro8×accum8=64，其余抓袋科学配置和6000步预算不变。原工作台严格恢复及固定阶段验证通过后启动；现有120秒巡检监管预检、正式训练和三保存点验证/交接，不启动008闭环，不清理计划内权重。

## Task40 开门专项（2026-12-01，当前plan v052）

用户授权独立通用N1.7基座、仅开门skill_1、原始完整任务语言、180/20、stride1且16动作全部位于阶段内的单A100训练：6000步、Batch64、LR1e-4 cosine5%warmup、完整保存2000/4000/6000，沿用train007实际网络与阶段采样配方。真实registry解析为task040_8f4e844fcf43。用户已明确指定006、GPU1（UUID GPU-a9b38e95-c9d0-2d81-d4cc-793682058936）及seed42。核实旧006已受保护永久清理并保留归档回执；新preflight002不覆盖001或重编号007。用户清理后磁盘实测573GB继而639GB，容量阻塞解除；15:10:43提交实际预检job b1k2026__v0__v00__train006__preflight002，已暂停2、严格恢复4步及100样本阶段验证通过。正式job b1k2026__v0__v00__train006已于15:23:44提交，GPU1 worker754128已真实更新至26/6000步，七组模块更新及有限梯度已核实。既有120秒巡检持续监管与归档交接；仅GPU1验证，2000/4000/6000及必要恢复权重保留。完整任务、证据和实际请求见[workflow/open-door-task.md](workflow/open-door-task.md)。不改公共训练框架、不停止其他作业、不自行闭环或清理其他权重；最终交接统一评估Agent，等待单卡双环境10有效回合。

## Task40 stage local acceptance (2026-11-30, plan v044)

User requests all acceptance in docs/workbench/b1k2026-stages/13-ready-for-local-run.md. After target-device stage audit, use a newly allocated engineering identity for only the last actual Task40 stage, stride1 and original task language, generic V0_0 initialization, unchanged 180/20 split and two-A100 Batch64 recipe (2×micro8×accum4). Execute4 optimizer steps with complete pause2/resume and final held-out validation. Formal6000-step training is preview-only, not authorized to start. Preserve independent v042 work and every existing/frozen job; physical tolerance parameters require measured calibration and user approval. Detailed acceptance plan: docs/workbench/b1k2026-stages/workflow/plan-v004.json.

## Train005 stride and continuation framework (2026-11-30, plan v036)

The user's full Train005 task supersedes earlier Epoch presentation restrictions: expose raw frames, effective anchors, consumed decisions, sample-equivalent epochs and actual shard cycles separately. Add observation_stride1(default)/2/4/8 before native shard generation; Train005 uses8 phase0, preserving continuous16-action supervision and fixed held-out validation. Implement completed-run additive training that retains optimizer/RNG/cursor with explicit phase LR/scheduler and independent lineage; prepare Train0016000→15000 only, with no formal continuation launch or default LR choice. The latest user instruction supersedes v035 automatic launch: finish implementation, CPU sampling audit and shared Workbench regressions, then pause. No GPU preflight, strict-resume training, formal launch, enqueue or automatic dispatch until renewed explicit authorization. Preserve all other jobs, historical results and native archival. Details: train005/task.md and workflow/plan-v036.json.

## Training-detail latency optimization (2026-11-30, plan v034)

User requests fixing slow training-detail reads. Profile remote execution, payload transport and browser loading before changing the existing Workbench detail path. Keep every recorded display metric and true Epoch semantics, retain full raw evidence through its existing download, and prevent duplicate pending frontend reads. No new training, validation, services or scientific changes; deploy through the existing Workbench sync and verify measured before/after latency.

## Actual Epoch and clear Loss display (2026-11-30, plan v033)

This supersedes the v032 sample-equivalent Epoch display. Count a complete dataset traversal only after every rank has actually consumed its assigned shards for that pass, using the native shuffled-all-shards schedule and recorded consumed cursors. Never label sample/frame quotients or Trainer budget fractions as Epoch. Missing historical evidence remains unrecorded. Show Step, actual Epoch, training Loss and checkpoint-bound validation Loss as primary metrics, with separate training/validation plots; fold diagnostics, per-group errors and validation management. Preserve scientific configuration, immutable workers, checkpoints and all prior evaluation obligations; no new training or GPU validation is authorized by this UI/statistics task.

## Epoch and fixed-validation parity (2026-11-30, plan v032)

User requests the Epoch and validation functionality available in the historical2025 Workbench. Implement in the existing shared UI/API and Benchmark worker; keep train004 running from its immutable snapshot. Display truthful with-replacement sample-equivalent Epoch and actual shard schedule Epoch; do not reinterpret Trainer budget fractions as data passes. Fixed held-out validation follows the historical native five evenly spaced valid anchors per each of the20reserved episodes,seed42,unchanged training statistics, per-sample fixed noise and flow times. Record flow loss and normalized/native-inverted physical action errors by group. Preview/start from existing exact checkpoints without optimizing or modifying training data flow. Preserve all v030 evaluation obligations. Publish and accept actual results separately from CPU/browser checks,using the user's existing backend publication authorization.

## Authorized data-loading repair (2026-11-30, plan v031)

User authorizes pausing train004 to remove synchronous shard-preparation stalls. Preserve its exact scientific recipe, model/optimizer/scheduler/RNG/data cursor and6000-step total budget. Pause through Workbench at a complete optimizer boundary; implement bounded independent-process CPU prefetch with unchanged per-shard seeds and consumed cursor. Verify sample tensor equivalence, training RNG isolation, cross-shard/epoch recovery and process cleanup before source-bound Workbench engineering resume of the same run. Do not restart from generic weights or overwrite original snapshots. Existing v030 validation/closed-loop obligations remain pending and unchanged.

Train the first B1K-2026 / GR00T N1.7 V0_0 Task40 baseline for 6000 optimizer steps on two A100 GPUs, then refactor the repository into shared Workbench code and Benchmark-owned implementations. The user selected this order: finish and verify the training checkpoint before starting the broad code relocation.

Canonical run ID: `b1k2026__v0__v00__train001`. Artifacts: `Output/B1k2026/v0/v00/train001/run.json`, `data_manifest.json`, `stepNNNNNN/checkpoint/checkpoint_manifest.json`, and task-scoped `stepNNNNNN/eval/taskNNN/evalNNN/evaluation.json`. The training manifest records only datasets actually used; each evaluation is nested under its exact checkpoint and task. Task40 data remains isolated at 180 training / 20 validation episodes. Use A100 GPU 0 and 1, effective batch 64 (`2 × microbatch 8 × accumulation 4`), 6000 optimizer steps and full checkpoints every 2000 steps. Preserve the existing A100 GPU 3 job and all other jobs/resources.

The first formal training has already been previewed and started after a successful two-rank update and strict pause/resume preflight. The user subsequently authorized repository-wide code migration in parallel with that active job. Continue the active run and verify its step6000 checkpoint/report while refactoring the whole project—not just B1K-2026—according to the latest workflow plan: clearly separate shared Workbench frontend/backend/interfaces from each Benchmark's data, training, inference, simulation and evaluation implementations. The worker uses its immutable snapshot; do not restart the Workbench or alter that snapshot. Do not create a second frontend or duplicate shared code.

The prior permanent cleanup of B1K-2026 training/evaluation outputs is complete and recorded in `workflow/identity-reset.json`; historical identities remain discarded audit data and must not be reused. Shared Workbench routes stay shared, and Benchmark-specific implementations belong to their own Benchmark packages. This task includes architecture and artifact support for task-scoped evaluations, but result records must only exist for tasks actually evaluated and must bind the exact checkpoint, task/data, protocol, seed and Workbench job.
# Baseline acceptance follow-up (2026-11-29, plan v022)

User needs a usable Task40 N1.7 baseline before architecture changes and authorizes one necessary retrain plus overnight resource use. First compare already-complete step2000/4000 checkpoints with unchanged native serving against the step6000 evidence. Each checkpoint gets10 independent instance/seed episodes, across instances0/1 and seeds0..9; retain native success/Q and videos. Acceptance requires evidence of actual grasp/placement/door/heating behavior and reported complete-task success, rather than decreasing training loss. Do not label a baseline accepted while results are pending. New training, if warranted, must use the shared Workbench and matching strict-resume evidence with a new allocated run identity. Detailed findings: `baseline_assessment_2026-11-29.md`.

## Overnight baseline control (2026-11-30, plan v023)

The user reiterates retraining authorization and asks to use idle A100s. Run one lower-learning-rate control concurrently with the active evaluations. Start independently from the identical generic N1.7 base and reset optimizer; preserve all train001 scientific values except peak learning rate1e-4 →1e-5. Use A100 GPUs0/3,2×8×4=64, same Task40 180/20 split, frozen LLM/visual, tuned projector/DiT/VLLN, cosine with5% warmup, WD1e-5, state dropout0.2, seed42,6000 updates and full saves every2000. Workbench must allocate a fresh train identity and validate matching pause50/resume100 preflight before formal submission. This tests an LR hypothesis; it does not establish why N1.6 performed differently. Existing four inference ports were redundant because connection-isolated sharing is supported; preserve already-running episodes and use one service per checkpoint for subsequent evaluation submissions.

Plan v024 supersedes GPU placement above: user explicitly permits four A100 ranks if only inference is active. Explained configuration and rationale before any training submission. Prefer4×micro4×accum4=64 on GPUs0/1/2/3 with the same fused AdamW and scientific values; verify real coexistence/headroom during strict preflight. Retain2×8×4 on GPUs0/3 only as a measured-capacity fallback with its own matching preflight. No four-rank Batch128 or optimizer change is authorized by this placement adjustment.

Plan v025: user explicitly requests continuing and deleting preflight outputs. After strict acceptance and verified formal launch, permanently delete the exact temporary preflight tree through Workbench preview/confirm, retaining only small evidence/cleanup receipts. Preserve all formal checkpoints, native evaluation results, data and other jobs.

## Shared queue/resume repair (2026-11-30, plan v026)

User requests N1.7 queue and strict-resume parity before any additional training. Implement in the common Workbench API/UI and persisted device queue, preserving active train002 and its frozen source. Completed engineering preflights should automatically archive small proof and use protected cleanup after their matching formal worker actually updates; never delete active/resumable or formal checkpoints. CPU/browser tests and real GPU deployment/acceptance are separate milestones. Existing architecture prohibits an8765 restart during active training; obtain explicit HTTP-only reload authorization or wait for the worker to finish.

No third recipe is selected or submitted: the1e-5 control still needs closed-loop results before an intermediate3e-5 trial has demonstrated value. Keep current180/20, generic initialization, Batch64,6000-step scientific choices fixed. Investigate the identified serving/training image-preprocessing difference before attributing a loss of capability solely to LR; do not change dropout, scheduler, normalization or freeze scope speculatively.

## Authorized train003 overnight queue (2026-11-30, plan v027)

The user explicitly requests backend publication now and delegates selection/submission of exactly one train003 without further questions. This supersedes v026's deployment pause and provisional no-third-run decision. Reload only the8765 HTTP manager with KillMode=process, preserving active remote training/frozen snapshots, inference and simulation workers; sync new control source through the existing Workbench.

Select a single-variable intermediate peak LR3e-5, a bounded bracket between original1e-4 and current1e-5, rather than changing several unproven scientific factors. This is an exploratory baseline candidate,not a proven LR diagnosis. Independent reset from identical generic N1.7 baseSHA6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d; Task40 train180/validation20 manifest unchanged; fourA100 GPUs0/1/2/3,micro4,accum4,Batch64;frozenLLM/vision,tunedprojector/DiT/VLLN;seed42,cosine5%warmup,WD1e-5,stateDropout0.2,BF16/TF32,6000steps,fullsave2000. No architecture,normalization,sampling,language,loss or serving changes in this training.

Queue matching engineering preflight behind train002 with automatic pause50/fullresume100 and unchanged6000-step scheduler; queue formal train003 behind train002 and that exact accepted preflight. After the formal worker first updates, archive lightweight acceptance evidence and protected-delete its completed temporary preflight tensors. Preserve all formal checkpoints. Reuse the established closed-loop protocol for later exact-checkpoint comparison; no extra evaluation job or guaranteed performance claim is part of this queue submission.

## User-specified constant-LR control (2026-11-30, plan v029)

User explicitly authorizes independent train004 (after protected allocation confirmation), V0_0, notes「N1.7 Task40，LR1e-5固定学习率对照」. Clone actual workflow/low-lr-training.json; only scientific change is cosine → constant_with_warmup. Keep LR1e-5,warmup_ratio0.05 (=300/6000),4×micro4×accum4=Batch64,seed42,fullsave2000 and every other training/model/data/normalization/VLLN/action/noise choice unchanged. Reset model from identical generic N1.7 base and reset optimizer/scheduler; never inherit a trained checkpoint. User's recipe is approval; do not ask again.

Verify native Trainer scheduler support, exact300-step warmup/constant plateau and strict state restoration before formal start. Use the full6000-step scheduler for pause50/resume100 engineering preflight; clean only completed matching temporary tensors after first formal update. Record total and physical-group flow losses,global gradient norm,actual used/next LR,module updates,data coverage,memory and timing; summarize means per1000optimizer updates. Logging must not change loss/autograd/RNG/data order.

User explicitly requests fixed-held-out validation for all existing train001..004 checkpoints, overriding the default no-offline-evaluation policy for this task only. Same20validation episodes,sample IDs,noise,flow times and metric definitions; report normalized and correctly denormalized physical action errors. Run outside the formal training stream via shared Workbench. Also reuse/top-up matched native Task40 closed loops to>=10valid rounds per existing checkpoint,instances0/1,seeds0..9,temporalensemble,RTCoff,identical inference configuration; record success,Q,jitter and evidenced grasp/door/insert/heat stages. Preserve missing historical metrics as missing,not zero. Archive actual parameters/curves/results and short conclusion automatically when complete.

At intake train002 complete6000,train003 already trained2000 and saved a full checkpoint; its resume queue failed after automatic preflight cleanup. Preserve this run and existing evaluations; do not automatically resume train003. Prioritize train004 against explicit completed reference train002, not against unrelated train003 completion. Keep version V0_0,no memory/new architecture/data expansion or budget extension.

Plan v030 corrects v029's graph encoding: fixed validation and closed-loop comparison are parallel nodes, not adjacent nodes in the linear mainline. Scientific settings and acceptance are unchanged. Workbench submission binds v030.

## Epoch and fixed-validation functionality (2026-11-30, plan v032)

v032工程验收已完成：Epoch展示、固定验证preview/start/stop、真实数值/曲线/分机构误差/日志和归档接入。两个真实作业共200样本完成并核对相同样本/noise/time摘要；凭证见 `workflow/epoch-validation-acceptance.json`。当前验证由保存的checkpoint手动检查/启动，不包含自动保存点触发；其他权重的全部对照验证和闭环仍是后续实验义务。

## Scheduled recent-checkpoint evaluation (2026-11-30, plan v028)

User explicitly requests checking just the newly trained checkpoints and adding an evaluation only if none is complete or active, with one GPU/two environments or two GPUs/four environments. At inspection train002 is running beyond step3400, with a complete step2000 checkpoint SHA256 `bd2065b998bab50cc31a9da56b8bfd58b120f45ac584eb9dc98439cf01bb6f49` and no matching evaluation. train003/preflight remain queued without saved weights; train001 checkpoints already have completed evaluations and are skipped. Submit one train002/step2000 Task40 closed loop, preserving the established10-episode protocol: instances0/1, seeds0..9, five rounds per environment, temporal ensemble, RTC off, original task description, native success/Q and video24-step sampling. Use local4090 GPU0/two environments with a shared isolated A100 inference service. Preserve training and queued jobs. Acceptance for this scheduled submission is a verified real job and exact output, with results reported only when actually available.

## Task Progress migration acceptance (2026-11-30, plan v038)

User requests verification of the already migrated 2025 Task Progress, including real B1K-2026 simulation before using it for capability comparisons. Preserve all historical training/evaluation records; do not backfill missing progress from Q or goal progress. Compare the pinned original checker and ever-check aggregation with native Q and goal conditions. Use V0_0/train001/step006000 (SHA a74cb3304218b5cffaeadb59190c999df901b47ed22db24bf9e335af10b20a7b), Task40 instances0/1, seeds0/1, two episodes total, TE on and RTC off, unchanged 1.5x timeout and one shared inference service. No new training. Acceptance requires real checker transitions and independent JSON/timeline/video evidence, passing shared UI/history regressions, and an unchanged historical fingerprint. This engineering check does not establish baseline capability or statistical model superiority. Keep v037 performance preflights independent and release this check's policy service after the evaluation ends with no dependents.

# 抓袋专项训练授权（2026-12-01，plan v048）

验证去除其他任务阶段干扰后，GR00T N1.7能否学会精准抓取爆米花袋。用户已批准B1K-2026 / V0.0 / Task40，沿用train007实际阶段配方与采样器，仅选skill_3对应稳定ID `task040_1967bff4ce71`；完整任务原始语言、原180/20划分、stride1、窗口全部16个有效动作落在阶段内。独立初始化于通用N1.7基座，不继承train005或train007微调权重；网络、冻结范围、state dropout及优化器等沿用train007。

预算为总调度分配的空闲A100-B单卡，6000 optimizer steps，Effective Batch64，LR1e-4/cosine/warmup5%，完整保存2000/4000/6000及必要严格恢复状态。train007实跑是2×micro8×accum4=64；本次单卡候选micro8×accum8=64以保持microbatch和有效Batch，必须通过真实匹配预检。seed与开门/开机专项统一，由总调度确认并冻结，不能自动采用旧seed。4–6小时仅历史估计。

008仅建议号，由总调度和受保护分配器核验并预留；当前008已有不同性能预检，不能覆盖、抢号、手动迁移历史记录或复用旧凭证。工程预检绑定本次正式预留身份，不额外占正式号。A100-B UUID、唯一身份或统一seed未确认时报告阻塞；不改公共训练框架、不更改配方、不停止其他作业、不私建Git分支。

真实目标设备采样预览：训练68665有效窗口，180/180集；验证7410，19/20集，其中一集没有已标注抓袋阶段。维持原20集验证划分，明确19集参与阶段有效窗口指标，不重新切分或补样。预览不是GPU执行验收。通过原Workbench同配置preview/start/jobs、严格暂停/恢复和固定阶段验证后正式提交，记录initiator=agent、notes、真实run_id及最新agent_plan。

记录样本/窗口与覆盖率、总/分部件loss和梯度（重点左右臂与夹爪）、速度/显存、同一固定验证样本结果、完整实际配方与权重SHA及简短备注。完成后将三个实际Checkpoint ID、绝对路径、SHA、自动报告交接统一评估Agent，6000优先，其余保留作学习曲线对照；本Agent不自行启动闭环、不自行清理计划内权重。训练完成不表示抓取成功，等待单卡双环境10有效回合统一评估。新主线不撤销v047既有作业或其他Agent任务。

# 2026-12-01 overnight authorization (plan v047)

The user explicitly authorizes two formal6000-step Task40 diagnostic controls from the original generic N1.7 base: Stride8 phase0 single-A100 micro64/accum1/Batch64 with GC and pipeline2/2/1, and the audited final skill task040_b57d225aa65a continuous stride1 two-A100 micro8/accum4/Batch64 using the previously accepted stage recipe. Preserve original180/20, original task language, action supervision, freezing, normalization, LR1e-4 cosine5%warmup, seed42 and complete saves2000/4000/6000. Existing exact engineering receipts may be reused; otherwise perform only necessary matching preflights and automatically launch formal training through the Workbench persistent queue. No further user approval is required within this task. Do not shorten the scheduler or stop an unfinished formal run in the morning.

Explicitly run/reuse n17-heldout-five-anchors-v1 validation for existing/new complete checkpoints in the requested order; report stage protocol separately. Reuse/top-up the unchanged full-task protocol to10 valid paired instance/seed rounds for Train001/002/004 step6000, preserving videos and separating success from task progress. Preserve every other active job and frozen source. No additional performance sweep, LR search, new sampling framework/architecture, extra15000-step training or uncertified stage model closed loops. Retry only a determined recoverable engineering error once; report real blockers and bind all results to jobs and checkpoint hashes.

## 2026-12-02 追加训练目录统一迁移

Train007 append001 已归并为同一 Train007 实体和目录；不新增 Train 编号、不启动 GPU。实际迁移、权重摘要和路径映射见 [workflow/plan-v057.json](workflow/plan-v057.json) 与 [progress.md](progress.md)。历史追加身份保存在 `migration_archive/append001`，页面/API 使用 canonical checkpoint 路径。

## 2026-12-03 MemoryVLA Control MCP 接入（plan v059）

类别：工程；主题：MemoryVLA 工作台接入；方案：独立 FastMCP Streamable HTTP 服务复用现有 Workbench 与 CloudCLI 接口。

目标是让 ChatGPT 通过现有 Secure MCP Tunnel 读取工作台 GPU、训练、推理、评估结果，并监督固定项目内的 CloudCLI Codex 会话。服务仅监听本机，CloudCLI JWT 独立安全配置，写接口要求 `request_id`，项目、权限模式和停止范围均固定受限。验收包括工具发现、工作台数据一致、CloudCLI 消息读取，以及隔离测试会话的新建、续发和停止；不启动训练、推理或评估，不修改模型、UI、CloudCLI 或工作台调度。

## 2026-12-03 多起点抓袋与Radio核对（plan v069）

Agent Session：Codex /root单执行者；4090控制端。科研主题/方案 `rg-v00-stage` / `rg-v00-stage-bag`：Train008 12k、原权重/语言、TE on/RTC off，目标10个不同held-out episode/物理起点各一次，先认证3–5个再提交，4090GPU1双环境、A100GPU2:5583推理。原8180同快照重复只计固定状态诊断，不计泛化；不续训008。每回合交付视频、来源、实际步数及末端相对对象坐标；先交用户看视频，状态写“待人工视频核查”，不自行定性行为。

工程主题/方案 `rg-eng-eval` / `rg-eng-stage`：复用原动作认证，不放宽成功/恢复容差。8184实际工程job `20261203-204346-f05420bc`，3495原动作回放完成但认证失败，不能作为模型起点。该真实job的工程归属保存在本计划/进度，尚未宣称已写入不支持benchmark job类型的图谱绑定。

保持009原训练与30k评估 `c24833597ad6`；现批实际公共0/1（301/302）各5次，明确为重复诊断，保留产物。后续完整任务默认public0–9各1，跨checkpoint固定实例；40k评估人工决定。Radio本轮只做同SHA差异核对，不重复13回合或π0.5；审计见 `workflow/radio-same-weight-audit-20261203.md`。无依赖25k推理5582经正式API停止。实际回执与阻塞见progress；未新增训练/调度/Agent/分支。

# 2026-12-03 接续：plan v070

2026-12-04 v084：用户批准008实际总20k及12k同十态配对，完整暂停与配对身份已验收。正式推理入口仅共享live同步可用且会写5583活动源码，按用户指定边界停在只读留证：不停止5583、不同步、不重复preview/start，等待明确切换确认。详细SHA/状态/十态预算/最小正式切换步骤见workflow/train008-20k-receipt-v084.json；不跑14k/Radio、不改网络/工作台、不启动V0.1。科研rg-v00-stage/rg-v00-stage-bag，未产生新GPU job。

2026-12-04本轮接续计划v081：仅隔离同步main几何并做CPU/真实输入契约检查，14k只有现有同步入口可隔离且不覆盖5583时才提交。结果见workflow/geometry-acceptance-v081.md：16项CPU通过，真实几何provider未接通；同步固定共享live目录故14k未启动。008 PID2070782及20k完整停止请求保留，不启动V0.1，不改云端负责的网络/工作台代码。

沿用用户已授权的008多真实抓袋起点；仅一个执行Agent。工程先用已有官方DataPlayback初始化、精确HDF边界与短段原动作认证；不以目录名判断数据版本，不把工程采集/失败认证算模型回合。8182/8186/8188本地来源SHA可追溯，远端官方同字节未证实则显式标注。逐环境使用各自认证来源，至少3个可用真实状态后提交双环境模型批次；既有8180结果保留为基准，新来源不靠重复seed凑数。若只能受控袋位置诊断则独立标注，不冒称官方多实例。

标签正对照复用8180原动作446步成功；实际008样本CPU编码/解码及在线wrapper检查与物理闭环覆盖分别报告。Radio只有证明150k实际训练文本匹配后才安排1–2配对回合；元数据不足不重复已有失败设置。保留009训练及既有评估记录，不因0成功自行停止或新增训练。所有视频待用户人工核查，首接近/闭爪坐标沿用现有只读指标。

## 2026-12-06 v096：第二盘归档与严格配对基线

用户明确授权今晚在已有工程会话 `d2471469-9fd5-4b0c-a533-52af65e92d33` 完成存储迁移、最小入口修复和实际双卡训练；不创建Agent或会话。工程主线为核实盘与真实作业归属、完整迁移旧权重并验证恢复、接通严格配对基线入口和真实预检；科研归属 `rg-v00-stage/rg-v00-paired-v01`，计划 `workflow/plan-v096.json`。v095 V0.1 20k十态由原科研会话负责，本会话仅只读查询，不提交评估或重启其服务。

对照锁定真实V0.1 Train001冻结job SHA `d92984efeb1abb58992ac7e2dfa01e4490eb0393ceb4bad42a4c9ee0ba416783`。独立V0.0从同一通用N1.7基座重置初始化，原180/20划分、同008抓袋阶段、原采样、seed42、两A100×micro8×accum4=64、constant LR1e-5/warmup0、20k、4/6/12/20k完整保存，唯一科研差异为移除geometry/adapter。显式配对标志不放宽普通V0.0门禁，不继承工程预检权重。

第二盘必须实测独立挂载且本人可写；只迁移已结束、无活跃消费者的本人旧checkpoint。rsync暂存后逐文件SHA256/大小校验、完整恢复试拷验证、原子发布和可逆归档索引通过后才清理源副本，保留唯一副本、数据、录像、Train008及V0.1热权重。验收为释放至少110GiB、入口真实回归/双rank严格恢复及阶段验证通过、合法正式Train真实PID与首步/吞吐/预计进展，并接现有supervisor。明早目标是十态完整结果及基线真实进展，不承诺六小时完成20k。

