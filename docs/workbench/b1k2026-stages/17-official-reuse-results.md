# 16 官方回放与原生快照本地验收

状态：DONE（本轮16号任务范围）。官方单文件核验、测试、visual、capture及独立正常30Hz开门smoke全部完成。同步并普通合并main的1dd7c25，执行workflow/plan-v006.json；执行代码沿用该提交。用户已停止15号自研迁移路线，历史作业和报告保留。现有训练、8765和其他会话代码保持原状。

2026-12-01重复指令复核：main已快进同步至4d2663a（包含原验收提交96ba866）。重新核对本地raw实际大小/SHA、三份原始子报告SHA、所有候选scene SHA及边界RGB文件，均完整；8765再次查询三作业均complete，smoke仍为227步、final.open=true。第16号官方回放实现未变，复用已有有效作业，不重复提交GPU验证。新增第18号代码仅同步及CPU回归，未执行其认证、部署或发布。更新后测试：官方replay unittest 3通过；阶段unittest 81项、7跳过、其余通过；阶段及snapshot_requests pytest 75 passed、7 skipped、6 subtests passed。

## 官方单文件核验

使用现有`/usr/bin/python3`和已安装huggingface_hub，执行：

```sh
/usr/bin/python3 -m benchmarks.b1k2026.simulation.official_raw --download-python /usr/bin/python3 --write
```

HF仓库`behavior-1k/2026-challenge-rawdata`固定revision `f9d2901112993d75684223820eec70722806c2c4`；精确路径`task-0040/episode_00402800.hdf5`；大小79725797字节；官方LFS SHA256 `a9ad4856b0756c1c81b09923657ef49d73617bc8aa9c01ec3413242aca9e5812`。

本地`/nvme3/datasets/b1k2025_raw_task40_v2_audit/task-0040/episode_00402800.hdf5`经现有resource verify再次检查大小与内容SHA，完全一致，`reuse_existing=true`。无需下载或修改下载配方，不创建替代数据目录。原180/20 registry不变。生成清单`outputs/b1k2026-stage-audit-task040/official-raw-manifest.json`，SHA256 `77f023e9641c6fdf62ddf8cb229c32408f16697c1a401b74d9fe0af384151e1c`。

## 实际测试

| 命令 | 结果 |
| --- | --- |
| `python3 -m unittest discover -s tests -p 'test_b1k2026_stage_official_replay.py'` | 3项通过 |
| `python3 -m unittest discover -s tests -p 'test_b1k2026_stage*.py'` | 78项，跳过7项，其余通过 |
| `python3 -m pytest -q tests/test_b1k2026_stage*.py` | 71 passed，7 skipped，6 subtests passed；含stage_planning |
| `python3 -m pytest -q tests/test_b1k2026_snapshot_requests.py` | 1 passed |
| 仿真Python加原restore worker同一PYTHONPATH，运行阶段unittest | 78项，跳过6项，其余通过 |

跳过项不作为物理验收通过。

曾裸调用`/nvme3/envs/b1k2026-sim/bin/python`执行阶段unittest：2 errors/14 skipped，错误均因该解释器未注入原worker包路径而无法import numpy。沿用`restore_probe`的既有PYTHONPATH后上述回归通过；未安装或升级任何依赖。

## 官方作业与证据

入口沿用原BenchmarkManager的prepare/start/detail，GPU0实际free47460MiB，预览门槛16000MiB；UUID `GPU-49fbbb98-a702-2adb-f148-a55b95f77252`。GPU1既有外部VR、A100其他会话性能预检保持。未重启工作台。

| 模式 | job ID | 状态 |
| --- | --- | --- |
| official_visual_replay | 20261130-230235-6a96a037 | complete；780.27秒；8180，max_actions1209 |
| official_state_capture | 20261130-231555-28423ea3 | complete；713.45秒；contacts/control开启，max_actions1209 |
| official_snapshot_smoke | 20261130-232804-0627413a | complete；373.90秒；独立正常30Hz恢复并以227个原始动作真实开门 |

作业证据根：`outputs/benchmarks/web/20261130-230235-6a96a037/`。plan、restore-spec、state、run.log及restore子报告保存实际冻结源码与异常；边界图像及物理读回以实际生成文件为准。

已复用现有`stages.boundaries.decode`抽取原LeRobot三相机0/780/1209，共9张PNG；逐帧PTS精确核对，来源路径、帧号、PNG SHA均保存在`source-boundaries.json`，汇图`source-boundaries.png`已实际查看：0帧在客厅、780帧面向微波炉、1209帧门已打开。它们仅是原示教对照，不替代新版回放成功证据。

固定新版源码`a8247a8cc1633fe1ca0cc66aa07243d46c64f155`，原生OG3.9.3-post2/Isaac5.1环境。无模型、训练或正式评估；所有probe不签发execution_verified，不发布stage_bundle或开放阶段能力。

首个实际边界frame0：机器人世界position `[5.2154979706,3.0098750591,0.0049964041]`，base关节x/y/rz `-0.8939300179/-0.0816986337/2.9913203716`；袋子世界position `[7.5535778999,-0.4816097617,0.9761058092]`，均与历史真实旧版state0读回一致。三相机RGB已保存，head图实际查看与原示教同为客厅初态。

官方visual已完成：2421次原生回调，最后真实加载帧1209；匹配原始3322×23动作的唯一group为demo_0。0、780、1209帧共9张回放RGB，均无rgb_error。780帧机器人position `[6.1457748413,0.4347594380,0.0049951524]`，正对微波炉且open=false；1209帧open=true。0/780/1209的head图均实际查看，客厅→微波炉前→门打开，与上述原视频对照相符。visual无contacts/control，不当作正常动力学开门成功。

另已生成并实际查看`source-official-comparison.png`：左右分别为原示教与官方回放，覆盖三个边界、三相机。几何关系和开门事件对应；官方首帧head有单次渲染的纹理模糊，其余边界清楚。不以逐像素一致作物理成功判据。

visual通过后才预检提交capture job20261130-231555-28423ea3；GPU0再次free47460MiB。其候选、完整物理状态和异常保存在同结构的独立job目录。未提前提交smoke。

capture的frame0候选`candidate-skill_0.scene.json`已实际保存，SHA256 `71c4c1d85ec3933b704775e82d6d158d4d280503559adf55ffb237c9845017e9`：7项任务绑定；机器人具名root/joint_pos/joint_vel/non_kin/controller_groups/ag_obj_constraint_params完整；六组controller goal_set=true，目标和夹爪vel_filter已恢复；AG为空；popcorn的n_particles=270、particle_counter=270、uses_local_poses=false。动态frame0真值on_bar=true。候选restore_verified=false，尚不作为30Hz恢复通过。

capture已完整通过：0/780/1209三组图像和物理真值齐全，无rgb_error；1209帧open=true，head图实际查看与原示教一致。三份候选全部restore_verified=false：

| before_action | 候选 | SHA256 |
| --- | --- | --- |
| 0 | candidate-skill_0.scene.json | 71c4c1d85ec3933b704775e82d6d158d4d280503559adf55ffb237c9845017e9 |
| 780 | candidate-skill_1.scene.json | 3a1e965410576398e1f63798edb1832c7a34788d87a0c1af47b91418064228ea |
| 1209 | candidate-skill_2.scene.json | c89df500a8e736ee375070d5179681cbdda37974553de9ede18488ec334f696e |

开门候选skill_1的源区间为[780,1209)，pose_inventory覆盖244个场景对象和28个机器人关节；270粒子、AG空、open=false/on_bar=true/held=false。仅在capture作业state=complete后预检并提交smoke job20261130-232804-0627413a，预检精确绑定候选SHA、官方源与执行源码摘要，GPU0free47460MiB。

## 正常30Hz恢复与实际开门结果

独立smoke通过原生`og.sim.restore`载入完整候选、重新绑定任务；初始precondition=true、initial_goal_false=true。原始动作逐个执行，没有逐帧状态注入：执行227步后，逻辑帧780→1007，open由false变true，立即按提供的成功门禁终止。起终点均on_bar=true、inside=false、toggled_on=false、held=false、grasp_unknown=false。

| 恢复读回项目 | 最大绝对误差 |
| --- | --- |
| 244对象世界position分量 | 1.430511474609375e-6米 |
| 对象quaternion分量（允许同一旋转的符号翻转） | 1.1920928955078125e-7 |
| 28机器人joint position | 0 |

三项均小于提供的practice诊断阈值1e-4，未放宽阈值。本次证明该候选能在正常动力学下执行真实开门动作；不等于完整八技能、后续回合或恢复静置认证。原代码保留`restore_verified=false`、`execution_verified=false`，本轮未发布stage_bundle或修改生产catalog。

## 证据摘要与收尾

下表每项均位于`outputs/benchmarks/web/<job ID>/`，报告保存完整配置、输入/源码摘要及真实物理读回。原始日志、PNG、HDF5和scene JSON留在工作台产物目录，不作为大文件加入Git。

| job | 子报告 SHA256 | run.log SHA256 |
| --- | --- | --- |
| 20261130-230235-6a96a037 | b43ddafb0c5c1ead3f06b0ceaab72f6584a7c7172ccbe63bfab8eb5f749ac870 | f35aa166c9d2928c45d72c694693ae8d88d93c90c6428de8cf882732079e02bd |
| 20261130-231555-28423ea3 | e750a3b8a47b797243fe26c291cbc358725d4548bbcbe986d807c9a24f37e547 | f7353c2f403bef4e1624007bcf10f56ebe153de0ff472ac03d3792464ec19e8b |
| 20261130-232804-0627413a | 0a7cc2f2d9b49df6062172adc0dc54838185839e5414a625e9c92c2b6c4e6ad2 | c17cd11a02cf440e8ccbb101f2f95ee51cd164474e1d8c6fce2a953f6c1c1d40 |

子报告分别为`restore.official_visual_replay.json`、`restore.official_state_capture.json`、`restore.official_snapshot_smoke.json`。8765 `/api/benchmarks/jobs`再次核对三项均complete；本轮worker均退出，GPU0已回落1026MiB，外部进程1493945仍在两GPU上保持原占用。8765本机和A100监控ok；末次Ada监控ok=false，本轮未使用或变更Ada。未启动训练、未修改旧冻结快照或工作台UI；本轮无剩余执行阻塞。
