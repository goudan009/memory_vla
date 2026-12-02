# v058 有限巡检 · 2026-12-03 02:15 +08:00

计划SHA256：6ba01e01e54069087132e5d0a53a3922f3b669d5a89a0d5b381b178b55197578。本地Codex /root为当前协调器唯一GPU执行者；本轮只通过127.0.0.1:8765读取状态，无新GPU提交、重试或工程修复。截止仍为08:00+08:00。

## 本轮证据

- GET training/detail（device=a100、benchmark=b1k2026、arm=baseline、run=b1k2026__v0__v00__train008）：02:14:59，running，worker_alive=true，PID2887761，GPU0，6125/12000。6001–6050恰50条metric，lr_used唯一值1e-5；Batch1×8×8=64，constant/warmup0，完整继承Adam/RNG/cursor，保存9000/12000。step6125梯度范数0.34701207280158997、25.77038680523108 samples/s。checkpoint_index complete=true/step6000，尚未发布新9k/12k。父权重SHA7c7fc07a1db6c09bd329b3dfab44a9aa2c4c981e572dbc266377b293e79095c9。首50步验收通过，节点仍running。
- GET training/detail（同参数、run=b1k2026__v0__v00__train006）：02:15:04，paused12000、worker_alive=false、stop_after_step12000，历史PID2542217。完整checkpoint_index为step12000/SHA202f0e9a7d9879bd5ea99edaeeb56edac0bb69064b73169c2379524f7170f8ed，路径Output/B1k2026/v0/v00/train006/step012000/checkpoint。实测1×4×8=32不符v058，保留blocked，不撤销暂停、不解锁eval006-12k。
- GET launch/jobs?benchmark=b1k2026：02:15:05，开门ce825e6e0099/PID3709502/running/GPU0，eval004，stage_summary有效0/计划10、余10、无效0。关门7e25517e0311/PID3709688/running/GPU1，eval005，task040_ffd654eaff30成功1/有效1、余9、无效0、failed0、not_reached0。两个作业各2环境；未结束，不标complete，不据部分回合判断最终能力，未人工视频复核。
- 两评估产物分别为Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval004与eval005；视频在env01/videos、env02/videos。权重SHA均为原20k的2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8。进行中的视频文件数不当作有效回合数。
- GET inference/jobs?benchmark=b1k2026&device=a100：8033服务ready、PID2661336、host172.28.62.17、GPU3、SHA与原20k相符。两个活动评估的policy_identity均connection-v1/max_envs_per_service4；两个双环境已占用全部配额。未声称存在实时active_sessions计数接口；按已提交活动环境预留计算无2会话余量，开机节点waiting、retry_at=2026-12-03T02:18:00+08:00。
- GET services：local checked_at02:13:46，GPU0 27532/49140MiB、GPU1 30005/49140MiB；remote checked_at02:14:46，GPU0 36299/81920MiB、GPU1/2各32MiB、GPU3 13519MiB。进程数组为空不代表作业退出，按jobs的PID/worker状态对账。真实设备报告由现有archive生成，本轮未手造。
- GET training/jobs：009错误append001仍paused33766/worker_alive=false，原009complete20000，007complete12000/worker_alive=false。009、Ada、Git旧版预检blocked沿交接保留，不重复尝试。008-12k评估依赖未满足；抓袋及旧30k已验收结果沿用，不重复提交。

下一轮检查所有running节点；资源释放后重读认证task040_b57d225aa65a、先写意图、preview通过后start开机10有效回合。只在008完整12k与证据通过后推进其依赖评估。08:00后不派发新任务，运行中作业正常保留。本轮回执以原子rename更新；Git在共同flock下精确路径提交、获取远端并正常推送，不携带其他会话未提交代码。
