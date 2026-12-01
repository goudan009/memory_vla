# 工程任务1进度

> 当前动作：工程4/4有效单元已完成并归档；train007/step006000开机阶段10回合正在4090 GPU0双环境运行，推理只用A100 GPU2。
> 完成量：工程真实GPU单元4/4，0无效；train007评估运行中；正式训练0步。
> Agent Session：当前Codex会话（未提供ID）。
> 机器：server-4090；main@42c3753。
> 配置：最新workflow/plan-v004.json覆盖停止安排。原job续剩余4个工程单元，完成后train007开机10有效单元。

| 阶段 | 状态 | 证据 |
| --- | --- | --- |
| 身份、资源与接口核对 | 已完成 | main共享修改保留；登记eng026。旧8068在14:36后被其他会话释放，SSH确认PID/端口消失；经原推理preview恢复同权重服务到空闲A100 GPU2。不停止其他进程 |
| 阶段双环境与统一协议接入 | CPU通过 | 复用parallel父子执行、GPU锁、共享服务容量；2×5有效单元、seed42–51、同一认证场景；无效attempt保留及去重；stage_summary归档修复 |
| CPU、native与浏览器回归 | 部分通过 | 广pytest242 passed/7 skipped/15 subtests（68.51s）；后加双环境剩余续跑/显存门禁4项通过。sim Python unittest101项、6 skipped。官方wrapper/真实WS隔离3项通过（预期异常注入）；Node28项通过；阶段浏览器及shared browser通过。完整推理评估浏览器768px旧裁切失败，按任务边界暂缓 |
| 4090真实双环境验证 | PASS · 4有效/4计划 | 用户重新授权后原job1fe7757ed01c完成；GPU1同卡动作重叠785.916秒，独立恢复/reset/seed/动作/录像核验通过；暂停后只补2个剩余单元，完成证据SHA未变；0无效、剩余0。详情及显存CSV见下文 |
| train007六千步开机评估 | RUNNING · 10计划 | job571fe58ece30，GPU0双环境各5回合，seed42–51；A100 GPU2共享服务2111026:8069；准确权重摘要与原语言锁定 |
| 验收与统一评估交接 | 核心和工程运行PASS · 10回合待终态 | e54f45e核心提交、378bab8独立工程登记。请求/能力/谱系见handoff.json；无可直达统一评估Agent会话，未声称收到确认。10回合完成前后续队列不发布 |

14:36 HTTP-only安全重载：原main PID1693074→1811784，KillMode=process；重载前确认2026所有训练终态，其他GPU进程保持。共享服务旧PID3433784/start1442557038已由其他会话释放，不将历史ready当作当前可用。14:40原工作台training sync成功，仅部署源码，不启动训练；新推理preview200核对train005/step006000、原任务prompt、temporal_ensemble/RTC off、connection-v1/max4及GPU2。

14:43查到其他会话train008__preflight002 starting，遵守活动训练保护，不再次重载HTTP。14:44本轮工程冒烟start202；当前尚未终态，不宣布真实恢复/reset/动作通过。GPU显存以原nvidia-smi每2秒采集到gpu-device.csv及gpu-processes.csv，区分本作业与其他进程。既有归档入口refresh-run train005完成、errors={}；旧两个阶段批次各10有效（每阶段5），不再误显示0，Q明确不适用；不回填历史未记录指标。

用户最新指令「不要冒烟测试、预检，这些都跑过了」覆盖上面的运行安排。收到后立即经原pause接口停止本轮job；jobs确认paused、recorded_units0、remaining_units4。终止本轮两个nvidia-smi采样进程1818632/1818653。原推理stop接口确认本轮新服务PID645203/start1444677072/8068无评估依赖后发出停止，保留原始记录；没有停止其他进程、删除证据、续跑或派发后续作业。原v002仅留历史，不再执行。

本次仅有同卡场景加载重叠，无完整单元耗时、有效回合/小时或模型动作/录像结果；这些字段标为未产生，不用短时启动指标代替。既有CPU/native/browser回归沿用上述结果，不再重复执行。768px布局与中步严格恢复均暂缓。

15:38接续：train007训练原记录为task040_b57d225aa65a开机阶段、seed42/stride1，6000步checkpoint complete，SHA81c32471c0d8ac90148dddea01672c8e802ec44f51603ea063142240e38830aa，远端尚无对应评估。当前A100 GPU0=train008、GPU1=train006、GPU3外部任务，均保留；GPU2约35MiB空闲，用于本轮共享推理。4090 GPU0/1各有外部进程，free均超过原双环境门槛，仅通过原锁提交。既有工程job1fe7757ed01c仍paused/0有效，优先原计划续跑，不新建相同冒烟。

15:43 原推理preview/start成功，A100 GPU2服务PID904962/start1445039085、172.28.62.17:8068，jobs确认ready、connection-v1/max4及确切train005摘要。原工程job经resume preview/start恢复为running，父PID1899584/start345931116，输出及4单元计划不变，两个环境均在4090 GPU1。新显存采样写runtime-gpu-device.csv/runtime-gpu-processes.csv（本轮采样PID1900255/1900266），保留历史CSV；尚未产生有效回合，不提前判PASS。

15:59 工程job两个worker PID1900854/1900986均在4090 GPU1独立进程；seed42/43、连接172.28.62.17:8068。两环境各写出`restored`和`policy_reset`事件；roundtrip/stability均通过，各自三相机观测刷新，后续模型动作与实际`step`事件持续交错。两条trace单调时间表显示同一时段重叠执行。GPU1采样最高约40.5GiB/48GiB，本作业两PID约13.6GiB各，其余占用属于原有进程；GPU0未被本作业使用。首个stage unit尚在执行（各约380/858 control ticks），还没有终态单元，暂停续跑和视频有效性待后续核对。

16:15 两环境首单元均有效、0/2开门成功（858步stage_timeout）；每环境`model_action=step=858`且全部动作向量完全相同、reset各1次、open真值始终false。真实恢复耗时env01=391.607s/env02=392.354s，实际动作段分别789.430s/789.012s，二者重叠785.916s。两视频均H264 672×448、858帧/28.6秒，原artifact接口Range返回206 video/mp4。工作台pause后状态paused/130，2有效/2剩余；第二单元中断trace只有start/refresh/restored/stop、0实际控制步，没有记入终态分母。恢复调用自身为同步物理操作，pause等其返回后退出，未声称中步严格恢复。再经原preview/start，仍job1fe7757ed01c/原eval007，父PID1960751/start346135758，仅补原计划剩余2个有效单元。

暂停前后已完成证据SHA不变：env01录像44dc9f3307b1293dd90d22fca82e3486e836953080c0064318477d98a771f23f、trace7519e3c2ed4339968446f606cdd81dc16702dc1c8392b4af91255f9e135dc285；env02录像7bd4e931b82f2f3c0905adf0d249e85162d08f9e7695240c524cdb74a7624dd8、tracec94d8ad328cb3b01b80ff9e703a8e64c974b7840ac4799e103d3f86f8c31cc88。后续还须核对恢复没有重新执行这些单元。16:02后采样续写独立runtime-gpu-*-continued.csv，原CSV保留。

16:41 工程原job终态complete/0，stage_summary=4有效/4计划、0成功、0无效、0未到达、剩余0。seed42/44与43/45四条记录各858步，模型预测/实际动作逐条一致、reset各1次、恢复roundtrip/stability均true。暂停后首轮录像与trace四个SHA仍与封存值完全一致，首轮未重跑；中断attempt独立留在env*/interrupted。工程2×2全程用户重新授权后约58分（含启动、刻意暂停和恢复）；从首个unit_start到最后unit_stop 3235.250s，按该口径4.451有效回合/小时（含暂停，不作为持续吞吐）。原归档refresh-run成功errors={}，train005报告确切job行显示4有效、0成功、Q不适用且工程不入科研分母。录像首末帧已抽看；接口206/ffprobe帧数与858控制步相符。额外只读浏览器播放检查在Marionette握手阶段卡住，已结束本次自建浏览器，不报告通过；之前阶段/共享浏览器回归沿用旧证据。

16:42 train007开机10有效回合已start202，job571fe58ece30、父PID1998949/start346288652，输出train007/step006000/eval/task040/eval001；GPU0双环境、seed42–51奇偶分配、每环境5。A100 GPU2服务PID2111026/start1445274582/8069已ready，摘要81c32471c0d8ac90148dddea01672c8e802ec44f51603ea063142240e38830aa。工程train005服务904962/8068在无活动依赖后经原stop202释放，其他服务不动。train007-GPU采样独立train007-gpu-*.csv，当前0有效/10计划，正式10回合调度验收仍RUNNING；后续队列不发布。
