# 工作台诊断集成进度

## V111 safety

完成。18:31起核实systemd管理PID1645034/KillMode=process、所有工作台作业/auto状态；暂停2978a76a4f85从持久元数据在新管理器恢复paused/pid0；13文件SHA备份。A100 GPU0/1外部PID1482753不触碰。

## V111 publish

完成。18:33:39正常systemd restart一次，仅工作台PID→2155542；初始化后新诊断路由200。原server/HTML扩展及13文件SHA不变；暂停记录保留；所有作业ID集合保留。

## V111 live-browser

完成。真实Firefox三个实际source job，逻辑组成员映射、1102/1102/842步、真实抬升曲线、缺失值、三视频206、1图200解码；三benchmark切换及刷新0诊断请求。无fixture替换。

## V111 frame-audit

完成有界范围。10trace/46receipt/46capture SHA全通过；只独立绑定8187λ0tick0并CPU重绘、pending校验/原子发布1PNG+manifest，read()/image()/正式HTTP/Firefox通过。其余45帧未逐张发布，λ1图片/视频精确同步未验收，不重复评估。

## V111 handoff / receipt

完成。入口函数/字段/实际请求/兼容缺口和精确扩展diff见episode-diagnostics-v111-publication.md及diagnostics-v111/。生产源码0新增修改，没有新Agent、Git写、训练推理仿真启动或外部资源控制。发布相关60项CPU通过，原V110证据复用。服务现已正式上线，无需再次重载。

## V112 deduplicate / audit

完成。复用已有V111任务，协作列表仅/root，未发现另一V112发布。46个真实归档逐一校验transfer/receipt/capture/raw/trace SHA及post-TE实际float32动作。十态tick0三路RGB和真实terminal source/unit/attempt/seed独立通过；36个后续tick缺独立模拟端obs/request_id，只记原因不发布。

## V112 publish / live-browser

完成。CPU从真实NPZ重绘右臂/左臂/global各图，十态新增30PNG、含V111保留图共31PNG。共享色标，明确λ0有效残差关闭，旧manifest精确备份后同身份原子更新；48份原始元数据/trace文件SHA不变。正式API/image全部200；真实Firefox十态31张图全部解码、逻辑组source/native unit映射正确、10原视频206、刷新和三benchmark切换0诊断请求。无8765重载，PID2155542不变。

## V112 handoff / receipt

完成。12项CPU通过，compileall通过；最小本轮diff/逐态证据及云端逐决策接线片段见episode-heatmaps-v112-publication.md和episode-heatmaps-v112-handoff.md。未改生产server/HTML/模型/采集端，无新Agent/GPU/训练推理仿真/Git写；原λ1及后续36tick、视频精确同步仍未验收。

## V113 sync / cpu

完成仅两文件精确同步：973ceb9 decision_binding.py、36d6434 test_b1k2026_decision_binding.py，内容与blob逐字节相同，无Git写。CPU 16 passed/1 failed：新契约8通过1失败，既有行为/结果各4通过。失败来自fixture共享client list导致step修改也改到model_action；保留原测试和源码，不本地修复。

## V113 wire / snippets / receipt

完成CPU范围。10态46份真实raw数组、原生_batch_obs/forward/client和安装msgpack/服务端codec/handler经内存mock transport全部兼容；仅归档动作stub，无模型/GPU/仿真。tag应在batch后加入，batch前1×N明确拒绝。历史10条首帧因缺独立decision_observation不能升格新认证。具体源码、请求/EXECUTION_SOURCES、字段SHA和云端待修问题见decision-binding-v113-cpu.md及diagnostics-v113/，最终文字直接摘录。V112图与manifest、生产服务及所有既有本地扩展保留。

V113 postflight实核：两份文件仍逐字节等于指定commit blob；7个既有执行/服务文件、8个已安装源码文件、41个V112产物SHA均无差异。8765 MainPID=2155542 / active/running / NRestarts=0不变，GET /api/launch/jobs HTTP200，2978a76a4f85仍paused/pid0。证据diagnostics-v113/postflight.json；无生产发布。

## V114 sync / cpu

指定5文件云端增量已安全取得，无Git写；HTML仅诊断CSS/HTML/JS移植，逻辑组备注及资源版本本地扩展保留。CPU95通过/10失败/2跳过：诊断相关27全部通过（V113 fixture修复后9/9），失败均旧video_pipeline fixture缺b1k_metrics、假nvidia-smi列数过期；还发现硬编码旧输出目录。仅诊断，不本地修正式功能或测试。

## V114 one / ten

10个V112独立认证tick0重核真实job/unit/attempt/seed/checkpoint/trace、capture/raw/receipt/RGB SHA及post-TE动作，通过云端renderer CPU生成210张测试PNG；真实相机映射与V112精确末端link/global query。8187复制单元原云端publisher隔离追加21图通过。因广回归失败，正式发布0图，原31PNG/10manifest不变。

## V114 deploy / browser / receipt

PARTIAL。按用户失败交云端规则不重载8765、不发布新manifest。HTML候选在 [diagnostics-v114/candidate](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/workbench/diagnostics-v114/candidate/workbench/ui/result_viewer.html)，旧后端快照归档为 [diagnostic_presentation.py](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/workbench/diagnostics-v114/candidate/workbench/artifacts/diagnostic_presentation.py)、[episode_diagnostics.py](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/workbench/diagnostics-v114/candidate/workbench/artifacts/episode_diagnostics.py)；生产HTML恢复精确备份；新后端Python在工作区未重载。真实Firefox隔离候选1440×900/1920×1080三页签截图、独立三相机解码/HTTP200/共享色标/camera mass/零残差、逻辑组切换/跨benchmark/刷新/真实录像206通过；原视频浏览器回归五屏宽通过。不是线上新UI验收。报告episode-presentation-v114-validation.md、最小v114-increment.diff和postflight.json。现网PID2155542不变，2978a76a4f85 paused/pid0保留，旧31图线上HTTP200且SHA核验。
