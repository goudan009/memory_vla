# V0.1 / R1Pro真实几何残差抓袋对照

2026-12-06 v097已按用户授权完成6k同十态早期配对：10有效0成功0 invalid，与12k/20k均0/10；动作是否退化待人工视频核查。六job显式逻辑组、十视频Range206/全片解码通过，详workflow/paired-tenstate-v097-report.md。专用GPU2:5585已正式停止且PID/端口/GPU释放核验。train021原GPU0/1保持正常，04:01为2560/20000，4k未发布；其已授权早期评估待完整权重发布后去重接续，本轮未提交。

2026-12-06 v095已完成20k十态：10有效0成功0 invalid，六job全部complete、单逻辑组/十视频Range206且全片可解码，待人工复核；原5585专用推理正式停止并核实PID/端口/GPU释放。准确视频/来源/步数见workflow/paired-tenstate-v095-report.md；本轮未训练、未改代码。收尾只读发现并发客户端已启动V0.0 train021/GPU0,1，本Agent未提交或操作，勿重复派发。

2026-12-06 v095：用户明确批准已完成20k同十态配对闭环，锁SHA925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da，A100 GPU2推理，双4090仿真，不使用GPU0/1 A100。复用v092/v094入口、原geometry manifest/overlay和十态source/seed/预算/语言/TE on RTC off/官方FOV，显式逻辑批次workflow/train001-20k-tenstate-v095.json，分波不重复；视频待人工复核。V0.0训练仍被磁盘及入口阻塞，本轮不启动。

v094工程修复：结果分析已按显式manifest统一显示12k十态，保留原六job；页面视频URL已恢复，真实Firefox十回合播放和十个Range206通过。未重跑/改结果/改训练快照/重启服务，详workflow/results-v094-report.md。后端广告URL一行修正待正常安全reload，当前页面兼容已部署生效。

2026-12-05 17:44 v093接续完成：v092同一12k十态逻辑批次全部结束，10有效/0成功/0 invalid，十视频可播放，待人工复核。原eval001–006及job/物理来源保留；5585已正式停止且PID/端口/GPU释放复核。当前主训练16695/20000仍正常，未修改。新V0.0严格配对基线待其完成后使用GPU2/3，候选身份train003尚未预留、尚未提交；准确配置、旧入口最小接入缺口及至少61.68GiB预计磁盘不足已交workflow/dot-handoff-v093.md。以下v092首轮叙述为历史状态，以本条及receipt-v093.json为准。

2026-12-05用户新授权v092：正式12k checkpoint同原十态配对评估，TE on RTC off、原seed/预算/认证状态/任务语言、官方在线FOV；优先双4090各双环境。工程serve接入复用v090训练冻结几何，不改活动训练；新计划workflow/plan-v092.json。A100 GPU1经实时核对归属空闲已用于5585推理；GPU0实际其他用户PID2438073不碰。额外批准的无geometry严格匹配V0.0独立20k基线仅资源归属允许时启动（不是008续训），尚未启动或占编号。实际十态同一逻辑清单workflow/train001-12k-tenstate-v092.json，首4态已提交，余6态未提交，不冒充排队。视频待人工核查。

用户批准独立V_0_1方法，不是V0.0编号变更。原通用N1.7基座初始化，复用原Train008抓袋180/20数据/语言/阶段binding/冻结与优化配方，effective batch64，seed42，20k，保存4/6/12/20k完整状态。A100 GPU2/3、micro8×acc4，不使用0/1。复用v088真实inputs/model严格通过凭证，不从其工程checkpoint训练。用户授权本地最小工程接入/测试/安全部署，Git只读不提交；不得改网络/动作/假K。

历史发布K尚未确证，当前manifest明确false。2026-12-05用户正式批准方案B：本次科研对照采用官方回放配置重建的真实标定，历史发布K未确证作为限制，不再阻塞训练；原manifest与真实验收记录不改。授权原文见workflow/calibration-decision-v090.json。当前计划workflow/plan-v090.json；科研主题/方案rg-v01-localization/rg-v01-geometry-grasp，工程验收复用v088/v089。最终科学评估仍20k对原008同十个已认证held-out起点/seed，一逻辑批次视频待人工验收；不重复旧008评估。
