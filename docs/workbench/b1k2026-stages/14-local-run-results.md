# 14 真实本地验收结果

状态：**PARTIAL / PHYSICAL_INITIAL_STATE_BLOCKED**。2026-11-30，接续 `7260628`，按 [13](13-ready-for-local-run.md) 和 `workflow/plan-v004.json` 实际执行。不是 COMPLETE：目标设备数据审计、真实阶段训练暂停恢复、最终 held-out 验证及正式训练门禁预览已完成；原动作重建没有复现示教，物理认证与模型阶段闭环尚未执行。

控制端 server-4090 / 8765；训练端 A100 `172.28.62.17`；当前 Codex 会话，未提供独立 Session ID。直接 main，保留其他会话的 UI、前端文档与训练归档改动，不改旧冻结快照，不启动正式科研训练。工作台训练计划绑定 `Output/B1k2026/v0/v00/workflow/plan-v044.json` / `stage-acceptance`；v043 为并行性能任务，已经原样保留。

## 1. 目标设备资源与真实采样审计：通过

8765 services、A100 SSH、2026 training options/jobs 均实测可用，不存在本轮的 8765→A100 连接故障。历史 404 是旧 HTTP 进程未加载对应后端，不是 GPU 网络断开。

在原忽略配置 `configs/workbench_transfers.json` 追加固定配方，保留既有六项：

| 原资源流程 | 实际回执 |
| --- | --- |
| `task040-stage-audit-to-a100`，preview → start → status | job `9120b5d5fdd233adc213`，complete，2 文件，4,714,039 字节，逐文件摘要核验 |
| A100 入站资源登记 | `resource:1039a0f39f7bccb2fb87` |
| 目标设备 check_stage_sampling / device_audit | 真实 A100 manifest、固定 native Python、train/validation 各 40 case，共 80；全选 native 顺序、分片与 RNG 一致 |
| A100 catalog preview → write → register | `resource:f3b5724f477bbb8622e9` |
| `task040-stage-receipt-a100-to-4090-v004`，preview → start → status | job `a62fb601aece2c41bee7`，complete，2 文件，46,541 字节；清单见 `a100-audit-return-manifest-v004.json` |
| 4090 回传资源登记、catalog preview → write | `resource:a9f8f4480e989adea28d`；原 catalog 增加真实 A100 receipt |

注册表 canonical SHA：`ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0`。

目标 manifest：`/nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json`，SHA `2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786`。目标源码根是 `deployments/b1k2026_live`，不是 A100 项目根目录。实际 native Python：`/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python`。

A100 原始报告位于 `outputs/b1k2026-stage-audit-task040-v004/`，受控回传位于 4090 `outputs/b1k2026-stage-receipt-a100-v004/`：

| 文件 | bytes | SHA256 |
| --- | ---: | --- |
| `native-sampling.json` | 24805 | `f97641257d083c69d4811a7211abe4c3d4abf15738f7c6c20e5dac1a56be8395` |
| `task040.a100.sampling.json` | 21736 | `0adc04a6708110ebf5aae0901ae2cdd798d287e146540c45439d364a0111f774` |

两端 catalog 的末技能预览均为 train 180 条 / 45,822 anchors、validation 20 条 / 4,264 anchors；完整 native anchors 580,495 / 64,060。A100 `stage_routes.train=true`，本机 `eval=false`。只读响应的 `execution_verified=false` 保持不变；发布数据索引不等于通过物理执行验收。

## 2. A100 末技能真实训练与严格恢复：通过

真实工作台 job：`b1k2026__v0__v00__train007__preflight001`。

- 只选择末技能 `task040_b57d225aa65a`，continuous、原任务语言、stride 1，沿用 180/20 split。
- 通用 N1.7 底座 SHA `6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d`；不是从旧训练权重接续。
- A100 GPU 0 / 2，UUID 分别 `GPU-182f3808-2eaa-8d68-36cf-47cc6a008d70` / `GPU-996ed9bb-ef43-12e7-2d63-be949b64988b`。2 ranks × microbatch 8 × accumulate 4 = Batch 64。
- BF16 / TF32、gradient checkpointing、torchcodec / used frames；LR 1e-4、cosine、5% warmup，完整 scheduler 预算 6000。工程实际预算仅 4 步，暂停点 2；界面原配方的 6000 不代表启动了正式 6000 步训练。
- 原 `sync` 部署 digest `681cd6b3c3454f7905b8b10c5150cae6d49609c24638d60aa1f87c2efb8c1651`（181 文件）；运行独占该冻结源码快照，未覆盖。
- 工程 recipe SHA `be35a9b26f3aef0317b32f5072d1e5e826f5754f01a71518e1b968678de9a297`；stage binding SHA `61778cbbf46af8e5dd9be1fd3d05821927111b19d8707b66ae4dee421c4b345d`。

实际过程为 step 2 完整保存 → worker 退出 / paused → 原 resume preview → 排队恢复 → step 3、4 实际更新 → complete。直接恢复预览曾因 GPU2 被另一会话的性能预检占用而拒绝；随后原队列等待该作业结束，自动严格恢复，未抢占、杀进程或更改 GPU / Batch / 配方。

两 rank 恢复均记录 optimizer 537 项、optimizer_max_step=2、scheduler.last_epoch=2；各自数据游标 epoch0 / shard0 / offset64 / samples64。checkpoint 含 optimizer、scheduler、两 rank RNG 与 sampler 文件摘要。恢复后游标继续到 offset96、128，各 rank samples96、128，累计全局 samples192、256。

| optimizer step | 实际 LR | global grad norm | step seconds | rank0 peak bytes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0.1920758 | 89.3965 | 38529999360 |
| 2 | 3.333333e-7 | 0.2283704 | 7.7620 | 43418023936 |
| 3 | 6.666667e-7 | 0.1941636 | 104.2173 | 43408183808 |
| 4 | 1e-6 | 0.2255460 | 8.4857 | 43408183808 |

首步/恢复首步包含数据加载，不能拿稳态 7–8 秒当作全程吞吐。此为正确性工程预检，不为凑利用率增加训练量；A100 GPU0/1 的其他项目作业保留。

最终 checkpoint：`/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/preflight001/step000004/checkpoint`，SHA `87be83136b16c3bf897964efa88254cbc2fb93578905ab09f023a0c7a71f5569`，complete=true、parameter_update_verified=true、world_size=2、rank_update_verified=[0,1]。

证据在同一 preflight 目录：`job.json`、`metrics.jsonl`、`resume_events.jsonl`、`checkpoint_index.json`、`training_report.md`。恢复事件 SHA `ca9e21776fa92918d741bcb3f5dda31f78a517c992478737dcd959e3bce819f3`；最终 checkpoint identity 文件 SHA `65813a51021310dd735e14460140fb6d6a91c965ee2bc5cbec7bb081d70832f0`。没有清理该阶段预检的权重或接受凭据。

## 3. 最终 held-out 验证与正式门禁预览：通过

原 training validation-preview → validation-start，job `20261130-213954-c094444f`，complete，协议 `n17-stage-heldout-five-anchors-v1`。绑定上节实际最终 checkpoint 和 stage binding；真实 20 条 held-out 示教、100 个 eligible anchors，未训练验证集。

- validation_loss = `1.0636724720830504`，normalized action_mae = `0.821096240303023`。
- 实际验证计算耗时 `32.64634778723121` 秒，CUDA peak `6427708416` bytes。
- sample plan SHA `693209abe4dbdfda5423f22922a32500dfaba08d33dd69b068a056cd23520350`；noise/time SHA `e85095a52521679e0bfd272e23616567ea0240896407893cab42f316cb2cddf4`。
- 保存到 preflight 的 `validation/20261130-213954-c094444f.json`，11745 bytes，SHA `f8fb41ae12ee32ba9bfa05b7c8a299abc4a9c61168a11e5622853a376d229fbd`。

只验证正式请求：`b1k2026__v0__v00__train007`、formal_training_number=7、accept_preflight 指定上述真实预检；科学配置、数据、源码、stride、选择均精确匹配。独立训练号之间存在其他工程预检，因此显式用已完成 `train004` 作原管理器的 baseline dependency，并声明 enqueue=true；这只是正式计划预览，没有正式 start，也没有真正排入队列。

原 `/api/training/preview` 返回 HTTP200、formal_training=true、optimizer_steps=6000 和完整重算的 `stage_acceptance`。fingerprint `530d396e3db1117f0b4315fc5628fb2f9c1b1d6e8f5198f8c872f38b8985b8d4`；正式请求 recipe SHA `4f755cea29d322ea1dea060529ee5fbc3c7373ed6a2305baff5a358ef55d7afb`。该接口不返回 `ready=true`，不能据此声称资源已预留。接受凭证仅适用于该末技能 / stride1 / 双卡配方，不推广到其他阶段、stride 或硬件。

## 4. 4090 完整原动作重建：执行完成，但物理验收未通过

原 BenchmarkManager preview/start，job `20261130-210614-abff1bcf`，GPU0，mode=`native_scene_action_rebuild`，真实重放 **3322/3322** 原动作。场景导入约 205 秒，总 job 约 566 秒，原生子进程正常结束；探针设计上 returncode=1 / failed，明确不签发执行能力。未加载模型、未创建正式评估回合。

固定 BEHAVIOR revision `a8247a8cc1633fe1ca0cc66aa07243d46c64f155`，Isaac5.1 / OG3.9.3-post2。raw：`/nvme3/datasets/b1k2025_raw_task40_v2_audit/task-0040/episode_00402800.hdf5` / demo_0，SHA `a9ad4856b0756c1c81b09923657ef49d73617bc8aa9c01ec3413242aca9e5812`。job source digest `dc8cf9e78930cab5453ee8c46f43729fdd6f7b835f7057af13e3a4b1f05e8ed4`。

12 个实际边界记录：0 / 780 / 1209 / 1377 / 1840 / 2190 / 2610 / 2640 / 2880 / 3033 / 3300 / 3322。各边界均 open=false、inside=false、on_bar=true、toggled_on=false、held=false。780 导航边界机器人 (5.79333, 3.11574)，微波炉约 (6.11620, -0.69679)，水平相距约 3.83m；1209 开门终点仍 open=false，1840 抓取终点 held=false，2610 放入终点 inside=false。不将原动作执行完等同于目标达成。

### 首个实际偏差在 frame 0，而不是向量长度

原 HDF5 `scene_file` 记录的是场景初始存档，**不等于 demo_0/state[0] 的真实示教初态**。当前 restore_probe / stage_scene 只载入前者，没有迁移后者的实际初态。

只读核对旧版 serializer 源码 `registry_utils.py`、`entity_prim.py`、`rigid_dynamic_prim.py` 和 `get_uuid`：对象 UUID 为 float32(md5(name)%1e8)，entity 顺序为 asleep / root(pos,quat,linvel,angvel) / joint_pos / joint_vel。按 `robot_r1` 的唯一 UUID 84011472 定位，不把固定绝对 offset 用于所有帧；用 scene 中机器人名、root 与 28 关节结构交叉核对。这仅是错误定位，**不是通用旧状态反序列化或迁移器**。

| 初态来源 | base x joint | base y joint | base rz joint (rad) |
| --- | ---: | ---: | ---: |
| scene_file joint_pos | -0.0000019574 | 0.0000047134 | -0.0000018471 |
| 真实 demo state[0] | -0.8939300 | -0.0816986 | 2.9913204 |
| 新版实际 frame0 trace | 0.0000883225 | -0.0000187219 | 0.0002603875 |

这些是同序虚拟底盘关节，不把旧 canonical root pose 与新 base-link 世界位姿直接相减。scene 初态与真实示教初态 yaw 相差近 3 rad，原动作从错误起点执行，已足以否定此轮物理认证前提；不以新旧序列化长度差作为唯一理由。

原示教 zed 相机 780 边界图已实际查看，机器人正面对微波炉。定位原视频：`videos/observation.rgb.zed_link_camera_0/chunk-040/file-005.mp4`，该 episode 起点 518.633333s，780/30 后为 544.633333s。只读抽帧产物 `outputs/b1k2026-stage-audit-task040/source8180-boundary780.png`。原图不能替代新版重放录像；本轮探针没有生成新版动作录像，不声称已完成三相机逐帧等价验收。

本机完整证据：`outputs/benchmarks/web/20261130-210614-abff1bcf/`。`restore.native_scene_action_rebuild.json` SHA `f76b146876152899ad61ce27d43bb1bbc62812329c3c70a3c564d438211850e0`，`restore-spec.json` SHA `05c5f66fc7bcba7e8c4f6a9a85bb37f8f6e84f020c25dd11c9c888bfa24ef509`。原 catalog 未增加认证集合或伪造 snapshot。

## 5. 回归、HTTP 与部署

| 实际命令 | 结果 |
| --- | --- |
| `python3 -m unittest discover -s tests -p 'test_b1k2026_stage*.py'` | 73 run，7 skipped，其余通过 |
| 同上，使用固定 N1.7 native Python | 73 run，1 skipped，其余通过；该环境无 h5py，系统 Python 覆盖相关 HDF5 检查 |
| `node tests/test_workbench_stage_selector.cjs` | 通过 |
| `node --test tests/workbench_adapters.cjs` | 27 passed |
| `python3 -m pytest -q tests/test_b1k2026*.py tests/test_workbench_shared_controls.py tests/test_task_stage_api.py --tb=short` | 184 passed，7 skipped，6 subtests；70.28s |
| `PYTHONPATH=.:evaluation/scripts:train python3 tests/workbench_shared_browser.py` | Firefox，三 Benchmark / 五宽度 / 共用交互通过，全部写请求为 fixture |
| `python3 tests/b1k2026_stage_browser.py` | Firefox，真实八阶段 catalog / 作用域与过期响应隔离 / 五宽度通过，无真实写请求 |
| 新源码原 `workbench.api.server.Handler` 临时端口只读检查 | 两端 options / sampling preview、stage_selector / stage_scope / training / adapters 静态文件 HTTP200 |

两份 Firefox 脚本首次并行运行争用了固定 Marionette 2828 端口；仅停止本次归属明确的测试 Python，串行重跑通过。未停止用户 Firefox，也未把这次进程碰撞当产品功能通过。

8765 旧主进程自 19:57:36 起运行，后续生产模块还需安全重载。本轮重载预检时真实发现另一会话 `train010__preflight001` running，按架构规则**没有执行 restart**，保留活动冻结源码训练。交付前再查，独立性能作业 `train011__preflight001` / `train012__preflight001` 仍在运行，不等待全局空闲或打断其他实验。原主服务的 GET catalog 已可查询回传审计；不能据此宣称新增全部生产 dispatch 已部署。后续只能在所有相关源快照训练退出、安全清点推理/评估身份后重载原 `memory-vla-web-8765.service`，不另建工作台。

## 6. 尚存关卡与继续条件

1. **初始化工程缺口**：实现并验证实际 demo state[0] → 新版命名机器人/对象/控制器/抓取/粒子状态的受审计初始化；不能只拷几个关节便声称全场景等价。至少先证明 frame0 初态和原动作语义轨迹恢复，再测噪声与稳定性。旧格式通用状态迁移本轮未实现。
2. **物理参数缺少批准**：`seed`、`propagation_steps`、`roundtrip_atol`、`stability_atol`、`position_tolerance_m`、`yaw_tolerance_rad`、`hold_steps` 仍须真实校准与用户批准。没有自行选默认值或放宽容差。故未启动 native_stage_certification，未运行 stage_bundle --write。
3. **真实诊断与视频**：认证阶段集合为空，所以单阶段、连续三阶段、非连续独立、物理成功/衔接、暂停与冻结剩余续跑均未实际 GPU 验收。未回退完整任务，未冒充官方 public-test / Q。
4. **生产重载**：等待当前独立工程作业释放安全窗口后，通过原 HTTP 服务部署并再核对交互；fixture 与独立 Handler 检查不是这项的替代。
5. **正式训练**：本任务只授权预览。即使阶段门禁通过，也没有启动 train007 正式训练；后续启动须用户明确授权，并重新核对最新源码/配方/数据/预检精确匹配。

本轮没有模型闭环样本，不能报告模型成功率或用离线 loss 宣称 Task40 阶段技能已学会。数据与 GPU 恢复验收结果可复用，物理与生产验收继续保持关闭/待验收。
