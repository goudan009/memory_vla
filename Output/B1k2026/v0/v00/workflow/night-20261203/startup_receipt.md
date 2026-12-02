# v058 首次本地接管回执

类别：科研（原20k阶段能力与低LR续训）+工程（同步/归档/持久值守）；执行：本地Codex /root，4090控制端，2026-12-03约02:10北京时间。方法V_0_0，Task40，唯一计划v058，截止08:00；不新增训练编号。

已在共同Git锁内同步main至d6e3ce4并完整读取最新资源补充，必需源码f3c9489为祖先。8765原服务保持运行，未重启训练/推理/评估worker。

| 节点 | 实际状态与证据 |
| --- | --- |
| eval20-open | ce825e6e0099运行中；原20k/eval004，4090 GPU0双环境10回合，认证8180、原任务语言。 |
| eval20-grasp | 复用b0ded3c75cd8/eval003：成功0/有效10，无效0，10个录像；原20k SHA匹配。 |
| eval20-close | 7e25517e0311运行中；原20k/eval005，4090 GPU1双环境10回合。 |
| eval20-switch | 尚未提交，等待4090及共享8033服务会话余量；现有认证开机阶段已查明，后续协调器自动推进。 |
| train008-continue | b1k2026__v0__v00__train008已通过additional preview/start，PID2887761，原6k完整状态至12k；GPU0、micro8×accum8=64、constant1e-5/warmup0、保存9k/12k；首50实际lr_used另行核验，不把配置当实测。 |
| train009-correct | 错误append001已完整暂停于33766、worker退出且GPU释放。正确原20k回退preview HTTP400：已有continuation，现有入口不能保留旧证据同时回退；局部blocked，不覆盖旧25k/30k。 |
| train006-continue | 发现既有续训实际Batch32、原目标20k，与v058不符；lr_used实测1e-5。已设置12k完整保存暂停边界；合规Batch64科研节点blocked，不自动解锁12k评估。 |
| eval-old30 | f16ea76cebe4已complete，10个原生回合与10录像，保留旧权重结果，不重跑。 |
| ada-check | 独立推理options拒绝；阶段preview缺少Ada部署registry task040.json。未安装环境、未启动GPU任务；局部blocked。 |

原20k SHA：2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8。008原6k SHA：7c7fc07a1db6c09bd329b3dfab44a9aa2c4c981e572dbc266377b293e79095c9。旧30k SHA：7d0562181242f87c1340a48b9f3ea613306bc36d127dc3bdcf634cee8b28167a。

研究图谱已核对现有保存归属：阶段拆解训练rg-v00-stage；008抓袋rg-v00-stage-bag；006开门rg-8c5307b6-e4d7-4a21-82dd-db254e5bd25a；009沿用现有增加训练步数方案rg-2884d571-6783-4702-bed4-c32a654b1206，不覆盖用户备注/结论。

值守接入：已安装Codex CLI的隔离无GPU回执测试成功，invocation=returned、cpu-receipt=complete；night_coordinator原有7项CPU回归通过。新memory-vla-night-20261203.timer/service复用既有脚本，每3分钟唤醒、patrol.lock排他、900秒有限巡检、恢复先对账、08:00后禁止新派发。用户linger=yes。旧v047巡检会继续派发旧验证/评估，已停其timer并确认服务退出，全部已提交GPU作业保留。

归档timer每5分钟生成真实设备报告；Git同步timer已active/enabled。archive测试15通过；git-sync测试7项中2失败1错误，根因Git2.34缺少merge-tree --write-tree：正常ff/up-to-date可用，分叉历史预检/自动合并blocked，不安装、不绕门禁。其他会话有未提交公共代码，自动publisher据规则延期；本Agent仅在共同锁下精确提交自己执行记录及真实报告，不提交他人代码。NVMe2跨盘兼容未验收，不用软链接发布权重，不删除任何历史checkpoint。

下轮：核验008首50个lr_used及006到12k完整暂停；跟踪开门/关门结果并资源就绪即派发开机。阶段结果按成功/有效/无效与录像独立呈现，Loss不替代闭环结果。08:45云端汇总读取本目录及reports/training/night-20261203/status.json；启动回执不表示整夜任务完成。

02:11实测更新：008已运行6043，前43个真实lr_used均1e-5，仍待满50；006已paused12000、worker_alive=false，完整12k SHA202f0e9a7d9879bd5ea99edaeeb56edac0bb69064b73169c2379524f7170f8ed（Batch32历史续训，不能算v058合规）。新night timer已active/enabled，下轮约02:14自动唤醒；会话退出不影响systemd用户服务。
