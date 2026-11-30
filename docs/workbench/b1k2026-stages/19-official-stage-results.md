# 19 官方八阶段本地验收实测

状态：RUNNING。2026-12-01，接续18号任务书，main包含4d2663a，执行起点47645ab。计划为workflow/plan-v008.json：用户本轮明确授权依据实测确定认证参数。正式训练0步，不重复16号下载/visual，不使用15号旧状态迁移，不修改旧冻结快照。其他会话未提交改动保留。

控制端server-4090 / 8765，仿真GPU0 UUID GPU-49fbbb98-a702-2adb-f148-a55b95f77252，49140MiB。启动preview free47462MiB，required16000MiB。外部VR进程1493945、A100其他进程保留。本轮开始时8765仍为旧HTTP源码；按手册使用同一BenchmarkManager.prepare/start，原worker及持久作业目录，可由8765查询。

## 已完成回归

| 实际检查 | 结果 |
| --- | --- |
| 系统Python unittest discover，test_b1k2026_stage*.py | 81项，7跳过，其余通过 |
| pytest test_b1k2026_stage*.py + snapshot_requests | 75通过，7跳过，6subtests通过 |
| 原restore worker PYTHONPATH与仿真Python，同一unittest | 81项，6跳过，其余通过 |
| node tests/test_workbench_stage_selector.cjs | 通过 |
| node --test tests/workbench_adapters.cjs | 27通过 |
| pytest test_b1k2026*.py + test_workbench_shared_controls.py + test_task_stage_api.py | 205通过，7跳过，6subtests通过；71.44秒；torch弃用警告1项 |
| python3 tests/b1k2026_stage_browser.py | Firefox八阶段索引、全选原生、未认证partial拒绝、设备/过期响应隔离、五屏宽通过；无真实写请求 |
| PYTHONPATH=.:evaluation/scripts:train python3 tests/workbench_shared_browser.py | Firefox共用结果、标注、备注、训练控件、三Benchmark、五屏宽通过；写请求均mock |

## capture：8180完整官方候选

作业 `20261201-001920-c8eb0e81`，mode=official_state_capture，episode8180/max_actions3322，GPU0，实际启动00:19:20。产物位于`outputs/benchmarks/web/20261201-001920-c8eb0e81/`，含plan.json、state.json、restore-spec.json、run.log、官方子报告及实际候选和PNG。

固定BEHAVIOR a8247a8cc1633fe1ca0cc66aa07243d46c64f155，OG3.9.3-post2 / Isaac5.1。raw demo_0 SHA a9ad4856b0756c1c81b09923657ef49d73617bc8aa9c01ec3413242aca9e5812；官方HF revision f9d2901112993d75684223820eec70722806c2c4。复用16号已完成逐字节核验，无下载。registry canonical SHA ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0。

采集complete，elapsed1675.311940830201秒，6646次官方回调。八起点及三个导航终点均存在；实际明确加载边界为0/780/1209/1377/1840/2190/2610/2640/2880/3033/3300，共33张PNG，三路相机完整。没有把最终state[3322]声明为官方显式加载。3300真值为open=false、inside=true、toggled_on=true、held=false。

每份候选均244对象、28机器人关节、6组控制器、AG空、popcorn270粒子。全部候选SHA已逐文件核验，restore_verified仍false。

| 候选 | before-action帧 | SHA256 |
| --- | ---: | --- |
| skill_0 | 0 | 2f11f2a7781e3b0841af81caae15c69f43e673cdec9ddfd57e960a992cf944cd |
| skill_1 | 780 | 46d9a90c2cbc672cc03bfdb517e7ff392cf1019cd8cff43a604d3b98c424a5fa |
| skill_2 | 1209 | e4f87a59fb5dee49e522b85af6b55de1715d717c245fc9ed9b086196dc644924 |
| skill_3 | 1377 | 52e021b77760486d95256c224021a0cda212a8d57b8ca9a9a3aacb6bac54c822 |
| skill_4 | 1840 | 3b1c6b81bd70b886460c8da9c08eef8406fcc5ff4e9644d46f1bc3140db61d88 |
| skill_5 | 2190 | 289f843e63372cc532b465c6f3af582d0d10fba5f494d734259473a96a682bc4 |
| skill_6 | 2640 | 5168f5928cffc6abe1767c06f135a0229601848b1405f1460c34f1acf7b3a661 |
| skill_7 | 3033 | 91526346d54a1922bc8c31c36acd32a1fd159543c1b7494c40ba41e68f5de6d9 |

官方子报告SHA `397ccdbb4e8f574a83cec5a01b496197ccb34057df3e34869c7481275159d711`，restore-spec SHA `ef647dfde2203869956a8f9eda21f5e23eb1842155ec28e7262bbb4b1fe52450`。已实际查看780/1840头部相机、3033三相机。末段耗时较长；不猜测其内部瓶颈。退出前Kit property窗口异步回调报NoneType.scroll_y_max，原日志保留；native_returncode=0且全部采集证据完整，此为退出期界面错误，不据此推断物理认证通过。

### capture期间发现的抓取证据限制

1840帧袋子已离开台面，图像中靠近右夹爪，但官方回放的candidate-specific `is_grasping` 为FALSE(-1)，左右均如此，保存的`ag_obj_constraint_params={}`。不能以图像邻近替代真实抓取约束。

按systematic-debugging追查固定上游`OmniGibson/omnigibson/robots/robot.py`：deserialize在1183行建立空AG字典，只从1187行的`_AG_MAGIC`尾块载入约束；1957行起的assisted抓取真值读取真实`_ag_obj_in_hand`。该raw的3323×4951 state数组中，官方sentinel `float32(1e8+123456)`出现0次。旧记录缺少这类序列化约束，官方加载后为空，符合源码行为。未开发自研迁移或人工补抓取关节；后续依赖held前置条件的阶段必须继续按实测门禁判断。

## calibrate：重复恢复测量

两项独立作业已通过原manager预览并启动，均绑定上述完整capture，seed42、propagation_steps1、roundtrip_atol=stability_atol=1e-4、导航参考0.1m/rad、hold_steps1。这些是测量配置，不签发认证。

- GPU0：`20261201-004808-fb5dada2`，preview free47460MiB。
- GPU1：`20261201-004809-d566cafd`，preview free42305MiB；保留该卡外部VR进程。

两个job均complete，分别1143.41/1150.02秒。八候选重复测量结果逐值一致，两份子报告SHA均`66c7ae7b855368ad7204d024774b283c1ebc762cbd73f1b6f4f8670c2a2522d9`。8/8有测量、8/8在1e-4参考门禁未通过；外层passed仅表示测量完成，没有任何认证。

首四候选重复测量的世界位置误差均1.430511474609375e-6米、quaternion分量误差1.1920928955078125e-7、机器人关节读回误差0。physics-only单tick最大关节漂移0.0012624247901840135，物理真值保持。全部有popcorn位置数值差异；从skill_1开始另有particle_counter离散差异，当前1e-4参考门禁均未通过。原始失败保留，不以calibration外层passed代表认证。

按固定上游源码定位：MacroParticleSystem._load_state按当前原生粒子ID重算counter，env.reset加载初始粒子数量并未复位分配器；下一次scene.restore新建粒子使用后续ID。raw scene_file实读n_particles=particle_counter=263，而八候选均270；不能将这个初始集合误记为空。已增加最小适配，在原生scene.restore前调用现有system.reset()；不改快照、不手写粒子编号、不修改固定上游。另为原compare_state补充实际差异值和最大浮点误差，门禁逻辑不变。两项新回归先复现失败，再修复通过；阶段pytest77通过/7跳过/6subtests，广回归207通过/7跳过/6subtests（69.31秒）。原校准进程已载入旧模块，仍完成原始测量；修复效果须由新作业实测，不把单测当物理通过。

原报告的skill_4/6/7还有即时on_bar与capture不一致；这些关系值不在原生快照持久字段中。固定上游Simulator.load_state明确说明OnTop/Inside等空间关系在物理步前可能不准确；TensorizedRelativeState._get_value读取CPU mirror，step_physics刷新该mirror，但先前get_value的对象级cache仍须丢弃。现保留即时truth与deferred_truth_fields证据，roundtrip仍严格校验持久字段、pose、open/toggle/held/grasp；physics-only传播后调用原生obj.clear_states_cache，再将全部六项truth严格与capture对齐。没有忽略传播后真值不一致或伪造抓持。该场景的正反回归先失败、再通过，源码提交c395f09；粒子生命周期及差异测量提交b1774ff。

修复后两次独立实测：`20261201-011103-1846801a`（GPU0，preview free42983MiB）、`20261201-011104-545cee94`（GPU1，free42305MiB），8765确认running。源c395f09，仍复用同一capture。改用4个原生120Hz物理tick，覆盖完整30Hz控制周期；其余仍为1e-4测量参考，不签发认证。待真实数值与全部离散读回核验后冻结认证参数。

源c395f09的最终广回归207通过/7跳过/6subtests通过（121.82秒，torch弃用警告1项），原restore worker包路径及仿真Python的阶段unittest83项/6跳过通过。新回归严格覆盖传播后真值错误仍拒绝、数值容差不吞掉离散ID差异。另实际查看1377/2640/2880头部PNG：袋在台面、袋在打开的微波炉内、门关闭分别与capture一致。01:12核对到其他会话的train002/train004 step6000公开测试评估各两环境启动，原进程和录像保留，没有停止或接管。

01:22两份新测量均得到skill_0，结果逐值相同：离散字段与controller/AG均无差异，778项超1e-4的差异全部为popcorn位置；最大分量误差0.0016506314277648926米。4tick后世界位置最大漂移0.0003315061330795288米、quaternion分量0.0007795169949531555、关节0.0015563851047772914；全部六项truth与capture一致。其余候选仍在原生粒子重建中，尚不冻结参数。

粒子位置的只读诊断：从原候选朝向将239个三分量均超参考阈值的误差向量逆旋转回局部坐标，均值为[-0.0004985532059353201,-0.000058575392562727775,0.0015729685757198675]米，三个分量标准差分别7.73e-8/8.15e-8/7.69e-8米，向量长度范围0.00165088748–0.00165134251米。固定上游macro_particle_system.py:1302的getter添加旋转后的_particle_offset，而1325的setter仅在位置或朝向之一为None时减去offset，快照同时提供两者时重复计入球心偏移。此为确定性的原生读回限制；没有改快照、补坐标或改上游。最终容差须结合八候选完整重复测量，仍严格核对所有离散字段和物理真值。

01:25实时8765确认其他会话train005/train007正在训练，train002/train004 step6000各双环境评估运行，A1008062/8064为其策略服务；保留全部作业。两4090实测已用37476/41260MiB，本轮不再新增仿真作业。后续部署须先隔离验证原Handler并重新核对活动状态，不能直接重启8765。

## 后续关卡

certify、publish、diagnostic尚未执行。未生成认证bundle，未开放未经认证阶段，未重启8765。恢复稳定性和模型真实成功率不以单元测试替代。
