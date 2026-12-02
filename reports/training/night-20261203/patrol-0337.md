# v058 03:37 有限巡检

03:37(+08:00)有限巡检：008实跑7589/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，成功0/有效8、无效0、剩余2；seed42–49均stage_timeout534步，未人工视频复核。8033 ready/PID2661336/A100 GPU3仍有开机依赖，保留；8034旧30k服务未操作。已完成开门0/10、抓袋0/10、关门3/10复用。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T03:42:16.570096+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0337.json。

唯一执行者Codex /root，main 54d34f7，4090控制端；科研主题rg-v00-stage，008方案rg-v00-stage-bag。作业与权重来源均为8765实际接口，计划SHA256匹配。设备归档快照2026-12-02T19:36:50.787062+00:00，本轮仅提交自己的执行记录，其他会话未提交代码保留。后续由已有timer继续；08:00后不派发。

开机逐回合证据：

- seed42：stage_timeout，534步；/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval006/env01/videos/env01-ep8180-f3033-f3300-r001-a01.mp4
- seed44：stage_timeout，534步；/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval006/env01/videos/env01-ep8180-f3033-f3300-r002-a01.mp4
- seed46：stage_timeout，534步；/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval006/env01/videos/env01-ep8180-f3033-f3300-r003-a01.mp4
- seed48：stage_timeout，534步；/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval006/env01/videos/env01-ep8180-f3033-f3300-r004-a01.mp4
- seed43：stage_timeout，534步；/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval006/env02/videos/env02-ep8180-f3033-f3300-r001-a01.mp4
- seed45：stage_timeout，534步；/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval006/env02/videos/env02-ep8180-f3033-f3300-r002-a01.mp4
- seed47：stage_timeout，534步；/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval006/env02/videos/env02-ep8180-f3033-f3300-r003-a01.mp4
- seed49：stage_timeout，534步；/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval006/env02/videos/env02-ep8180-f3033-f3300-r004-a01.mp4
