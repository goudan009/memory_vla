# 16 改用官方回放和2026原生快照（取代15自研迁移路线）

依据14真实失败：场景存档不等于state[0]。停止 legacy_initial.py 的自研迁移，不删除历史实验。复用固定 a8247a8 的 replay_obs.py / HDF5PlaybackWrapper.create_from_hdf5 / playback_episode 原生接口（完整场景合并、旧状态schema对齐、init_metadata、状态恢复和transitions）。参考 Robot-Learning-Collective/behavior-1k-solution-2026 @68c7f91 的 agent/practice/practice_snapshots.py（Apache-2.0）原生 save/restore、task binding与pose误差核对；不复制整个代理或其他项目的pickle。Behavior-Skill仅参考其恢复/谓词机制，不引入旧版依赖。

本轮代码已提交，但以下命令必须本地实测。训练端及现有通过的预检凭证保持不变，不启动训练。

## 1. 下载：单个官方HDF5，不下载全集

在4090按AGENTS.md资源管理流程，使用已有可访问HF且安装huggingface_hub的Python（实际路径由Agent核对）：
```sh
<现有HF Python> -m benchmarks.b1k2026.simulation.official_raw --download-python <同一实际绝对路径>
```
仅查询HF repo commit和 task-0040/episode_00402800.hdf5 的真实LFS大小/SHA256；如果路径不存在/权限不足，停止报告真实错误，不猜文件映射。加 --write 生成固定清单 outputs/b1k2026-stage-audit-task040/official-raw-manifest.json。输出 reuse_existing=true 则现有旧文件摘要相同，不下载。否则把输出的单项recipe追加到忽略的 configs/workbench_downloads.json（保留其他项），通过原 resource download preview→start(expected_job_id)→status→register。目标 /nvme3/datasets/b1k2026-stage-raw-probe；已有目录冲突或缺权限则遵循资源管理，不绕过。工具本身不执行下载，下载代码直接复用 workbench/resources/downloads.py 的 hf_hub_download 固定revision、逐文件验证和生命周期。原180/20 registry不变。worker进一步精确匹配原始动作和state/action长度，不假定demo_0或文件同名即同轨迹。

## 2. 验证官方视觉回放

同步main并运行新增测试：
```sh
python3 -m unittest discover -s tests -p 'test_b1k2026_stage_official_replay.py'
python3 -m unittest discover -s tests -p 'test_b1k2026_stage*.py'
```
从现有 BenchmarkManager preview/start（核对可用GPU、冻结源码、现有工作台手册）提交：
```json
{"kind":"b1k2026_stage_restore","mode":"official_visual_replay","episode":8180,"max_actions":1209,"gpu":0,"notes":"官方回放兼容性验证，非模型评估"}
```
GPU0仅示例，必须以实际空闲GPU替换。这里复用官方默认视觉回放语义：关闭动力学/控制。报告frame0、780、1209等原始记录物理读回与匹配group。边界RGB尽量保存于同一job目录，若采集异常记录rgb_error；图像需与原始LeRobot边界核对。该模式无快照、不可认证闭环。如果官方wrapper仍报uuid/schema错误，记录堆栈、完整scene选择、HF SHA和版本，不回退自研向量迁移。先检查官方最新兼容修复是否适用于独立固定环境，不升级活动环境。

## 3. 动态候选快照与正常物理恢复

视觉回放成功后，以相同入口提交 mode=official_state_capture、max_actions=1209，include_contacts=true/include_robot_control=true；官方wrapper在此配置使用1000Hz短步传播，不等价于30Hz闭环。只在每个技能的真实before_action回调保存完整 native scene JSON，记录task binding、物体pose、关节和真值；所有候选 restore_verified=false。然后另起独立受控job：
```json
{"kind":"b1k2026_stage_restore","mode":"official_snapshot_smoke","episode":8180,"max_actions":1209,"capture_job":"<实际完成的capture job ID>","gpu":0,"notes":"正常30Hz恢复开门候选并执行原始余段"}
```
验证原capture已完成及源身份/候选SHA，用正常原生环境 og.sim.restore、重新绑定task、核查物体/机器人pose、开门前置条件和目标未满足，再用原始区间动作测试能否开门。不逐帧注入。1e-4仅为参考项目公开的pose roundtrip诊断阈值，非完整物理认证；不自动放宽。必须比较原始示教边界图、实际控制器和抓取/粒子状态，避免将1000Hz候选直接当作正式闭环场景。所有新模式只签发工程probe结果、execution_verified=false，不发布stage_bundle，不开启正式评估。通过后再将已验证的官方候选路径接入现有 stage_bundle/stage_job，复用原闭环和工作台，不重新实现物理状态管理。

代码引用：
- https://github.com/StanfordVL/BEHAVIOR-1K/blob/a8247a8cc1633fe1ca0cc66aa07243d46c64f155/OmniGibson/scripts/learning/replay_obs.py
- https://github.com/StanfordVL/BEHAVIOR-1K/blob/a8247a8cc1633fe1ca0cc66aa07243d46c64f155/OmniGibson/omnigibson/envs/data_wrapper.py
- https://github.com/Robot-Learning-Collective/behavior-1k-solution-2026/blob/68c7f912f521d25804a2eaf3245c993ea75411b4/agent/practice/practice_snapshots.py

本地任务：同步、元数据/下载、运行测试、按上述3个实际job递进执行、报告真实结果。不要重新写状态迁移器；若接口失败，记录错误和源码定位。不得直接将新候选写入生产catalog。
