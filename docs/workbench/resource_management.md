# 统一资源管理（人 / Agent 共用）

资源管理是唯一日常资源入口。已有训练、推理、评估不受页面更名影响。历史任务对比暂留，避免丢失旧记录。

## 执行顺序

1. 查询 `memory-workbench resource hosts`、各设备 `resource disks` 和已登记目录；下载前先对所有在线、已配置设备做资源查重，核对模型/源码 revision、数据 manifest、文件清单与摘要。目标设备已有且校验通过则直接复用/登记，不再下载。
2. 若另一设备已有校验通过的资源而目标设备没有，优先使用登记的 Workbench 跨设备传输配方（`transfer-options/status/preview/start`）；预览须显示精确源、目标、清单摘要、剩余字节和目标冲突检查，传输后逐文件复核并登记。不得把“源机已存在”误报成“目标机已就绪”。
3. 只有所有可用设备都没有目标资源时，才使用管理员配置的固定下载配方：`resource download-options` → `resource download-status ID` → `resource download-preview ID` → `resource download-start ID`。未配置或预检失败即报告阻塞，不擅自 curl/wget/git clone、shell rsync、创建环境、换源、改变版本或下载目录。
4. 传输/下载后台作业在目标设备执行；使用固定 revision、逐文件大小与摘要校验，先暂存再发布。锁防止同目标并行写入。状态持久化，服务重启后可查询；提交超时先查状态。失败重试同配方并保留已校验文件。完成后使用 register 登记。
5. 目录登记、创建、回收、恢复都使用统一 resource API/CLI。删除前核对依赖、数据价值及用户授权；训练 checkpoint 使用训练详情受保护接口。普通回收不释放磁盘。历史测试产物永久清理仅限专用固定范围：先生成带摘要预览，确认文本精确匹配，服务重新核对作业、进程和文件身份并生成审计回执；不得扩展为任意路径删除器。
6. 传输/下载不占用 GPU 作为训练任务，不为资源同步修改模型配置。正在运行的旧下载不要接管或重启；核对原任务后登记完整资源。

## 部署

下载配方位于 Git 忽略的 `configs/workbench_downloads.json`。跨机传输使用独立管理员配方，显式列出源/目标设备、绝对路径、revision/manifest 和逐文件摘要；禁止任意路径或临时 SSH 命令。下载配方只在资源查重确认其他设备没有可复用副本后使用。远程 SSH 复用现有设备配置。每个配方只允许一个明确目标；目标存在拒绝覆盖。目标根目录必须为真实绝对路径，禁止软链接。检查磁盘保守预留剩余清单+1 GiB；空间不足时先人工检查，禁止自动删除。

跨机传输接口为 GET `/api/resources/transfers?action=options|status&recipe_id=ID`，POST 同路径 action=`preview|start`、recipe_id=ID 与预览返回的 `expected_job_id`。CLI 对应 `resource transfer-options/transfer-status/transfer-preview/transfer-start`。2026-11-29已通过4090→A100的N1.7通用权重、固定源码和Cosmos逐文件摘要验收；其他配方仍以各自真实状态为准。现有下载API为 GET `/api/resources/downloads?action=options|status&recipe_id=ID`、POST 同路径 action=`preview|start`。既有 `/api/registry/storage` 支持 hosts/disks/browse/stat/size/register/mkdir/trash/restore。传输/下载任务状态以真实校验字节为准，不把启动当作完成。

固定历史清理接口为 GET `/api/resources/cleanup?action=preview|status&job_id=ID`、POST 同路径 action=`preview|start`；CLI 为 `resource cleanup-preview|cleanup-start|cleanup-status`。服务未重启时可显式指定 `--local-repo` 调用同一后端，但仍从当前8765核对实时作业。清理仅允许固定旧测试产物范围，确认摘要须与预览一致，回执写入 `reports/resource_cleanup/`。

## 实验管理与 Agent 正式训练

Agent 新训练经 HTTP/CLI 提交时必须显式填写 `initiator=agent`、简短 `notes`、规范 `run_id` 和 `agent_plan: {"version":"v001","node":"train"}`（节点值必须取当前真实计划）。工作台校验最新有效计划、节点及显式前置实验验收，记录实际提交回执于 outputs/workbench_agent_bindings/。预检不写提交记录。提交失败/超时先核对 jobs，pending 回执需人工核对后处理，不自行改 run_id 重试。该校验不等于对全部科学参数的用户批准，也不替代任务书。旧作业及严格续训不回填、不改身份。实验管理会按规范 run ID 自动关联训练记录，人工/Agent 来源按实际字段显示。

## 页面整合

训练记录默认隐藏已明确标记的工程预检（仍可切换查看，未分类历史不猜测）。推理评估仅在初始选择时优先匹配既有地址的就绪服务，否则只有唯一就绪服务时自动匹配；多服务需人工确认。结果分析页提供历史任务对比和单次结果 JSON 导出（含结果记录中的配置与回合数据、视频索引，不含视频文件）；历史对比兼容入口保留。通用资源回收在同设备存在活动/排队作业或状态不可查时保守拒绝，避免破坏当前实验；训练 checkpoint 仍走原受保护入口。此机制尚不是逐文件依赖图。

下载 start 请求必须带上 preview 返回的 `job_id` 作为 `expected_job_id`，GUI/CLI 自动传递，防止管理员在预检后改变配方。已存在的目标显示 existing，不当作下载完整。磁盘预检不重复计算已暂存且大小一致的完整文件，重启仍重新校验摘要。通用资源回收还核对服务监控及 4090 Benchmark 作业；状态不明时保留资源。

## 工作台交互

资源管理默认显示数据与权重；下载任务、磁盘空间分别为独立视图。下载状态摘要仅显示关键字段，原始 JSON 在详情中，已完成或已有目标可打开预填登记窗口，仍需确认后登记。训练页把低频配置与次要操作折叠；原始参数和证据仍可查看。任务对比打开时仅显示比较视图，关闭返回单次结果。旧历史对比入口保留兼容。上述 UI 改动不改变资源、训练或评估的后端参数与作业身份。

实验管理保留节点图，默认详情只显示所选节点的状态、进度、结果及相关操作；路径、原始编号和摘要收进折叠的技术信息。2026 规范 checkpoint 可选择仅回收权重（可撤销、保留评估），或永久删除权重及全部下级评估、录像和记录。合并删除必须经 `/api/training/checkpoint-delete`，显式传 `include_evaluations=true`、`permanent=true`，先 `preview=true` 核对完整清单，再携带 `expected_checkpoint`、`expected_subtree` 和 `confirm=true` 确认。任何活动推理/评估依赖或预览后目录变化均拒绝；执行中跨机失败返回部分完成结果及 `outputs/checkpoint_deletions/` 回执。不得通过直接删除父目录替代此流程；历史记录不扩大清理范围。


## B1K-2026 source snapshots and experiment artifacts

B1K-2026 remote code publication now uses the existing SSH transport but
does not update `deployments/b1k2026_live`. The live tree is retained for
legacy processes. Runtime files are hashed, transferred to a fresh staging
directory and atomically published under `deployments/b1k2026_snapshots/<digest>`.
Existing matching snapshots are verified and reused. A failed copy or hash
check must not change any old snapshot. The task.md and plan-v*.json files
are separately published under `b1k2026_metadata/<digest>`; changes to
research plans do not invalidate runtime code. Training and inference
preview/start automatically ensure the required source; strict old resumes
continue using the original frozen run source. New native inference service
records include the actual adapter source. Do not delete old snapshots
while any job/receipt refers to them.

For local experiment evidence (including geometry captures), register an
explicit immutable file set from a real directory under outputs or
Output/B1k2026. This adds a local-only registered artifact recipe to the
existing transfer service; it does not introduce a new file copier or
arbitrary remote destination API:

```bash
python3 -m workbench.resources.transfers --register-artifact \
  --source /actual/project/outputs/actual-acceptance-bundle \
  --target-host a100 \
  --file native_observation.npz \
  --file native_observation_receipt.json \
  --file geometry_camera_calibration.json
```

Use the actual source and list every required file explicitly. The output
contains the recipe_id and configured target path. For a geometry input
acceptance bundle include the real URDF, robot-only USD, measured calibration,
verified manifest, asset receipt and original observation/provenance as
needed. Use relative asset references within the bundle and execute asset
acceptance on that actual manifest before copying; do not rewrite old
receipts or change the manifest hash without revalidation. The receiver
must verify the transferred files and use the exact original Train008
processor/statistics and training split. Recording-profile intrinsics are
not proof of historical dataset calibration.

Then call the existing resource transfer-preview / transfer-start (with
expected_job_id) / transfer-status lifecycle. The registered target is
derived from the configured device project and artifact identity, never
supplied by browser clients. Registration does not start a transfer; a
completed SHA-verified publication is required. Re-registering identical
files reuses the recipe; different bytes produce a new identity. No
arbitrary path writes or overwrite of prior verified artifacts.

Native unified evaluation pipelines mark a service as evaluation-owned only
when they actually start a new process. The existing Workbench control
process checks these receipts every 30 seconds, stops the exact process
through the normal stop interface after all known consumers end, and
records the eventual terminal state. Active/queued/submitting/paused,
interrupted or unknown consumers protect the service. Manually started
or reused services are not automatically claimed. Multi-batch manually
managed experiments still explicitly release their service after their
last planned batch, not between batches.

### Local acceptance / rollout

Do not deploy while existing evaluation processes depend on mutable local
source. Use the existing shared Git lock and merge/isolated sync rules;
preserve heldout-exact and other local modifications. Run:
```bash
python3 -m unittest discover -s tests -p 'test_b1k2026_stable_operations.py'
```
Also run the existing native training/inference, evaluation pipeline,
auto-evaluation and resource-transfer regressions in the actual repository.
Then, using the existing management-only service reload mechanism, verify
old records are retained, source preview/start selects a new verified
snapshot, changing only a plan leaves runtime digest unchanged, and a real
registered artifact reaches the target with SHA256 verification. Verify a
new evaluation-owned service actually stops once its last consumer ends;
no live process may be stopped simply to exercise a test. No new research
training or GPU benchmark is authorized by these engineering changes.

## 当前数据与仿真

核对固定上游、数据清单、场景及实际设备。训练的数据切分与评估场景/seed 分别记录；快照候选、认证和正式结果不要混用。历史采集与验收见[归档](../archive/README.md)。
