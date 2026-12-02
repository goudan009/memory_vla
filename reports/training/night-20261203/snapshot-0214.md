# 夜间实际进度快照 · 北京时间2026-12-03 02:14

来源：02:13:51起直接查询8765的training/jobs、launch/jobs与training/detail，另查systemd真实状态；本快照立即发布，不等待整夜任务完成。科研与工程仍按已批准v058执行，截止08:00，不改变科学配置或预算。

## 1. 当前执行

- A100 GPU0：Train008低学习率续训正在实跑，累计6106/12000，worker_alive=true。原6k完整状态继承，micro8×accum8=64，constant1e-5、warmup0、保存9k/12k。前50个真实更新6001–6050的lr_used全部1e-5，已验收。
- 4090 GPU0：原00920k开门阶段job ce825e6e0099运行中，eval004；GPU1：关门阶段job 7e25517e0311运行中，eval005。每项2环境各5回合。当前stage_summary均recorded0/10、remaining10、invalid0，已各出现2个录像文件；未结束，不填成功率。
- systemd本地夜间协调器正在执行首轮生产巡检，MainPID3720933，invocation=sending，patrol.lock由该协调器持有。本会话仅核对状态并上传独立快照，不另起GPU执行者。

## 2. 009、007是否暂停

| 实际作业 | 当前状态 | 说明 |
| --- | --- | --- |
| b1k2026__v0__v00__train009__append001 | paused，33766，worker_alive=false | 错误学习率追加已安全完整暂停；stop_after_step33766，保留旧权重/日志。没有重启。 |
| b1k2026__v0__v00__train009 | complete，20000，worker_alive=false | 原20k基线已完成，当前被阶段评估读取。 |
| b1k2026__v0__v00__train007 | complete，12000/12000，worker_alive=false | 已完成而非本次暂停；目前没有追加至20k的活跃作业，不占训练GPU，不再追加或重复评估。 |
| b1k2026__v0__v00__train006 | paused，12000，worker_alive=false | 已在12k完整保存暂停，SHA202f0e9a7d9879bd5ea99edaeeb56edac0bb69064b73169c2379524f7170f8ed。Batch32与计划64不符，不计合规完成。 |

## 3. 新训练与阶段评估是否启动

- Train008已启动并真实更新，run/job b1k2026__v0__v00__train008，提交PID2887761；不是仅预览成功。
- 正确Train009原20k→30k尚未启动：现有resume preview明确拒绝已有continuation冲突，未绕过门禁、未覆盖旧同名保存点。
- 合规Train006 Batch64续训尚未启动；既有Batch32续训已暂停于12k，不能冒充合规实验。
- 原20k开门、关门已启动；抓袋复用已完成b0ded3c75cd8/eval003，成功0/有效10、无效0、10录像；开机尚未提交，等待4090及共享策略8033会话余量，由值守自动推进。
- 旧30k完整评估f16ea76cebe4已完成0/10、10录像，只归档，不重跑。

阶段权重身份：原00920k SHA2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8；diagnostic-stage-v1，认证8180，原任务语言，seed42–51，每阶段10有效预算。008原6k SHA7c7fc07a1db6c09bd329b3dfab44a9aa2c4c981e572dbc266377b293e79095c9。

## 4. 值守是否启用

- memory-vla-night-20261203.timer：active/waiting、enabled，每3分钟调用现有scripts/night_coordinator.py；service正在首轮巡检。已安装Codex CLI的隔离无GPU验收先前成功返回，回执complete；900秒有限调用、同计划排他锁、先对账防重复，08:00后不派发新任务。用户linger=yes，会话退出后继续。
- memory-vla-training-archive.timer：active/enabled，每5分钟生成真实报告和设备快照。
- memory-vla-workbench-ui-sync.timer：active/enabled，持续核对GitHub main。旧12月1日巡检timer已停用以防旧计划重复派发，已有GPU作业未因此中断。

## 5. 当前阻塞

1. 009正确回退：旧append记录冲突，现有入口不能同时保留旧证据并重新从20k启动；局部blocked，禁止手改索引或覆盖旧权重。
2. 006科学配置：实际Batch32不符批准Batch64；已完整暂停，不能解锁计划中的12k正式评估。
3. Git自动发布/合并：其他会话存在未提交公共代码，自动归档publisher按规则延期；本次在共同flock下仅提交此独立真实快照。Git2.34不支持merge-tree --write-tree，分叉预检受阻；正常无分叉推送可用，不强推、不stash/reset、不提交他人代码。
4. Ada：独立推理入口未开放，阶段preview缺部署registry task040.json；未装环境、未启动GPU任务。
5. NVMe2：跨盘保存/加载/续训兼容尚未验收，未用软链接发布权重。开机阶段是资源等待，不是全局停止。

上传后继续原计划：值守继续核对008与双阶段评估，资源释放后推进开机；独立任务不等待上述阻塞解决。启动记录见Output/B1k2026/v0/v00/workflow/night-20261203/startup_receipt.md，节点总览见同目录status.json。云端08:45按实际证据汇总。
