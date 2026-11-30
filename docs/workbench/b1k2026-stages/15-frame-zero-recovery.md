# 15 唯一主要工程阻塞：真实示教 frame0 初始化

依据 12d35b0 / 14-local-run-results.md。训练端真实目标设备审计、GPU严格恢复、held-out及正式门禁预览通过，保留冻结源码和凭证，不重新做训练验收。不要把此次仿真修复纳入已有训练配方源码哈希。正式6000步另由用户批准。工作台待安全重载。

## 先定位并修复真实初态，不再盲跑3322步

当前 raw scene_file 是场景存档，不是 demo_0/state[0]。真实底盘初态 base x=-0.8939300、y=-0.0816986、rz=2.9913204；新版初态近0。已经证明从错误起点运行原动作不能认证任何阶段。新旧序列化向量长度不等不是当前主要诊断指标。

优先复用现有 evaluation/scripts/v2_label_audit.py 的官方旧版 DataPlaybackWrapper.create_from_hdf5 + og.sim.deserialize 路径：仓库已有旧版环境和反序列化先例。确认旧 runtime 与本 raw HDF5 scene metadata 版本/资产兼容（尤其 OG3.7.0-alpha），不得假定3.7.2必然兼容。使用受控 BenchmarkManager/既有GPU租约，先只读取8180对应 raw episode_00402800.hdf5/demo_0 的 state[0]，保留实际源码版本、原始SHA、scene/room配置及完整消费长度。沿用原脚本的系统初始化逻辑，禁止固定绝对offset和直接把旧向量交给post2。

新增 simulation/legacy_initial.py 提供 export_initial(sim,group,robot,identity=...,output=...)：官方完整解码后在旧运行时同版本load并读回具名机器人关节及世界位姿；同时输出具名完整解码状态，作为迁移证据。旧版joint.dof_indices接口若不同，先核实旧实际DOF映射再改适配；不可默认字典遍历顺序等于关节顺序。此函数不启动仿真、不自动发布能力。

## 最小两轮物理诊断

1. 在已授权的新版独立 restore job 中构建同一个原始场景。先调用 apply_robot_joint_candidate(robot,evidence)，按名称映射全机器人q/qd，记录设置前后误差及实际base world pose；核对初始三相机图与原示教。仅该候选无法认证完整初态：root/world pose、对象、控制器、驱动、抓取、粒子状态仍需按旧解码具名字段与新版dump_state逐项建立映射并验证。不要把canonical root与base-link世界位姿直接比较。若名称/坐标/关节类型不一致，记录并修正显式映射，不吞掉错误。
2. 在真实初态迁移通过后先跑0→780原动作，检查到微波炉的实际距离、朝向及边界图；若正确再跑到1209验证开门，再跑完整3322。未通过短段就不要重复完整回放。全程不逐帧注入状态。若需新旧世界坐标变换，必须以同名静态对象与机器人世界pose证明，不凭目测定平移/旋转。

## 完成条件

- 初态映射覆盖实际机器人、物体、控制器、抓取/粒子与场景差异，明确记录可映射和不可映射字段；未完成时不得写 physical_equivalence_verified=true。
- 真实语义轨迹至少能按原顺序打开门、抓取、放入、关门、启动；不能只以导航终点或动作条数判成功。
- 根据恢复/静置重复测量提出真实容差，提交用户确认后执行 native_stage_certification。物理认证通过才能发布真实bundle并做单阶段、连续、独立诊断及录像/暂停续跑。
- 若旧版兼容解码仍失败，保留具体异常；比较可取得的新版原生状态数据或另建明确标注的2026诊断场景作为备选，不混用官方分数，不通过简单修改阈值绕开。

本轮新增是受控迁移辅助函数和CPU fixture，不是完整旧状态迁移器。未执行本地测试，未修改现有生产训练、stage_scene、快照认证或服务。先用系统Python执行 tests/test_b1k2026_stage_legacy_initial.py，随后旧版/新版两个真实运行时接线和实测。最终部署保留全部其他活动作业。
