# V112：后续正式诊断逐决策绑定接线（供云端实现，未部署）

本轮只发布已有归档；以下是基于实际本地源码的最小接入建议，不是已经存在的新API，不授权启动评估。不要修改冻结source，也不要把这些片段直接加进正在运行的服务。正式λ1采集必须保留原模型/TE/随机协议，只使用另行批准的诊断计划。

## 必须避开的现有陷阱

`benchmarks/b1k2026/evaluation/spatial_ablation.py:146-150` 会将**任何非空 `__spatial_diagnostic__`** 路由到已有paired单观测逻辑。该逻辑固定8182/8187/8188、seed42/43/44、首请求、重置/暖机/三条件。**不能把普通闭环逐决策身份直接塞进这个key**；否则并非原闭环。已有lambda分支在:210使用连接计数，:226-236保存的receipt没有真实job/unit/attempt。

最小方案：新增独立受控的传输元数据key（建议 `__episode_diagnostic_context__`），在spatial observer入口先pop并验证；不传入wrapper/model/processor，不改变`__spatial_diagnostic__`原规则。仅批准且metadata声明支持的诊断服务启用，常规服务不发送。客户端/服务端不得因不支持静默剥离或降级后继续声称有证据。

## 现有代码位置和真实字段

| 精确位置 | 最小职责与数据来源 |
|---|---|
| `evaluation/stage_native.py:50-69` `run` | `owner/job.json`是真实父作业；`job['job_id']`、`job['checkpoint_sha256']`，双环境在`parallel_environments`校验输出/serve_spec；不能用logical batch |
| `evaluation/stage_job.py:40-49` `execute_stage_plan` | 在初始化前生成实际`attempt_index`及`unit['attempt']`、`attempt_artifact_id`。把真实index传入initialize，不在unit_id的a01中猜retry |
| `evaluation/stage_native.py:148-168` `initialize` | 已有`unit_id/source_episode_id/seed/attempt/state_ref`；打开真实trace并记录unit_start。这里设置backend当前不可混用的unit identity |
| `evaluation/stage_native.py:127-143` `record_event` | 实际控制tick：model_action为t，step后为t+1；添加decision_request/decision_response事件，保留原日志语义 |
| `evaluation/isaac_stage_backend.py:79-96` `observe/infer_chunk` | `_batch_obs()`给即将forward的实际观测；在:87 forward前算SHA、发明确request_id；:93记录**post-TE实际动作**，不是predicted chunk |
| `evaluation/isaac_stage_backend.py:99-110` `step` | :104真正执行动作，:109 step确认；用pending decision绑定实际tick t→t+1，不添物理步/渲染 |
| `inference/server.py:44-101` `session_server_class` | 每WebSocket创建独立wrapper并安装observer，:97委托上游handler；新元数据在observer中剥离即可复用现有action响应，不必重造WebSocket协议 |
| `evaluation/spatial_ablation.py:141-146,210-240` `install/act` | 新key与paired分流；核对原始obs SHA和显式tick，receipt拷贝真实身份/request_id；不以connection counter作为物理tick |
| `evaluation/spatial_runtime.py:14` `observation_sha` | 现成canonical：按key排序，依次hash key、dtype、shape、连续原始bytes。客户端必须先把实际tensor转成与wire相同的CPU numpy，不能hash字典repr |
| `evaluation/spatial_diagnostics.py:253` `save_capture` | 现有NPZ metadata identity可扩充job/unit/attempt/request_id；实际node_names/layouts保留；捕获为空时记缺失，不制造均匀图 |
| `evaluation/stage_native.py:183-196` `finalize` / `stage_job.py:71-74` | trace写unit_stop并关闭后才计算最终SHA；terminal写完后publisher读取正式valid记录再发布。不能在trace内写自己的最终SHA |
| `workbench/artifacts/episode_diagnostics.py:145,174` `read/image` | 复用严格terminal/trace/identity/图片SHA；manifest位置由实际trace所属env + unit[-retryNNN]决定 |

以上evaluation/simulation省略前缀均为 `benchmarks/b1k2026/`。本地上游实际网络源码为 `/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8/OmniGibson/omnigibson/eval/utils/network_utils.py`：`WebsocketClientPolicy.act:118-153`打包实际obs，返回动作转torch.float32；`pack_data:298-315` tensor按原dtype转numpy，`WebsocketPolicyServer._handler:231-242`只返回action/timing。因此目前没有服务器receipt echo；可先用双方落盘的request_id join，不必新增response envelope或改上游文件。

## 最小片段：明确是建议，不是已实现能力

在stage_job当前实际attempt计算后保留index给initialize；由stage_native把登记身份提供给backend。seed指模拟器seed，推理噪声seed/schedule应独立实测记录，不用同一个字段冒充。

```python
# stage_job.execute_stage_plan, unit['attempt']计算之后（拟议）
unit['attempt_index'] = attempt_index

# stage_native.initialize，trace开启后（拟议）
backend.diagnostic_identity = {
    'job_id': job['job_id'],
    'environment': output.name,
    'unit_id': unit['unit_id'],
    'attempt': unit['attempt'],
    'attempt_index': unit['attempt_index'],
    'source_episode_id': unit['source_episode_id'],
    'seed': unit['seed'],
    'checkpoint_sha256': job['checkpoint_sha256'],
    'state_ref': unit['state_ref'],
}
```

在backend forward前，仅在明确启用的诊断服务发送新key；**其余observations不变**。请求身份沿同一实际wire内容计算；每个新决策用唯一request_id（可`uuid.uuid4().hex`），传输重试沿用同一ID，不重新抽样。下面省略验证及持久pending细节，云端应补在现有预检/协议内，而非建立第二套launcher。

```python
# IsaacStageBackend.infer_chunk:87之前（拟议）
wire_obs = {
    k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v)
    for k, v in observation.items()
}
context = dict(self.diagnostic_identity,
    control_tick=self.diagnostic_tick,
    request_id=uuid.uuid4().hex,
    observation_sha256=observation_sha(wire_obs))
self.record_event('decision_request', **context,
    rgb_sha256={k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                for k, v in wire_obs.items() if k.endswith('::rgb')})
outgoing = dict(observation)
outgoing['__episode_diagnostic_context__'] = context
actions = self.evaluator.policy.forward(obs=outgoing)
# 不额外forward/reset/改变TE，不输入physical_state/contact/held。
self.record_event('decision_response', request_id=context['request_id'],
    observation_sha256=context['observation_sha256'],
    action_float32=actions.detach().cpu().to(torch.float32).tolist())
# model_action和step也带同一request_id；step完成后diagnostic_tick += 1。
```

服务端在`act`开头新增key的pop/批准身份验证，**仍保留原KEY paired行为**：

```python
# spatial_ablation.install.act（拟议，须与正式scope校验一起实现）
obs = dict(incoming)
context = obs.pop('__episode_diagnostic_context__', None)
paired_identity = obs.pop(KEY, None)
if context is not None:
    # validate_registered_episode_context应来自已批准scope，而非信任任意客户端。
    validate_registered_episode_context(context, checkpoint_sha, mode)
    assert observation_sha(obs) == context['observation_sha256']
    assert context['control_tick'] == expected_tick_for_current_unit
# paired分支仅由mode=='paired'或paired_identity触发，不由context触发。
# 稀疏选取依明确context.control_tick；receipt/save_capture身份增加：
ident = dict(context, connection_id=connection, lambda_value=value,
             decision_id=context['request_id'], checkpoint_sha256=checkpoint_sha)
# receipt保留原physical_action及noise_sha256，新增actual action_dtype/shape/SHA，
# 客户端用实际float32转换验证model_action和step；不能只匹配相似动作。
```

正常模型λ1无需运行paired三条件；只在批准稀疏tick保存真实捕获。不得自动复制lambda0容错/重放路径到正式模型。现有observer在chosen分支为测量等价运行plain/measured两遍，正式评估接线必须由科研代码所有者确认开销及RNG/TE状态等价；不能在本轮数据发布中顺带改变。

## 封口及自动发布

1. terminal valid已写入、unit_stop关闭trace、最终trace SHA真实算出后，再从`read(directory,row)['identity']`取manifest identity。
2. 新的只读publication binding sidecar记`job_json_sha256/terminal_sha256/trace_sha256`，逐决策记录`request_id/obs SHA/receipt SHA/capture SHA/raw SHA`以及实际动作float32→model_action→step的核验。trace SHA只存在于封口后sidecar/manifest identity，避免自引用。
3. 必须匹配source job/unit/attempt/seed/checkpoint、t及t+1、实际观测/动作；失败时仅该帧不发布并记原因，不能将单观测/其他lambda条件绑定为真实回合。
4. 复用V112 publisher的pending逐文件SHA、同身份manifest原子发布、旧manifest精确备份与PNG不覆盖；原trace/score不回写。新λ1以其自己的receipt/capture为准。
5. 前端继续使用`_diagnostic_run`及`_diagnostic_episode_key`，无需新增一级页面或通用启动开关。现有manifest/image API就能读取；真实视频同步未认证仍null。

## 已有真实请求/receipt（非新启动授权）

现有服务归档：`Output/B1k2026/engineering/workbench-reliability/spatial-lambda-serving-request.json`；包含device=a100、gpu_index=2、port=5585、精确Train00120k、`residual_diagnostic="lambda0"`。本轮没有提交它。

真实8187 tick0 receipt：`outputs/eng028-lambda-core-rollout-20261206/connection-39c858503dc84388ba0334c7d8555a1b/tick0000-call0.json`：checkpoint SHA `925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da`，obs SHA `7087c5acb06bbbcbc49cce94de89aa110ffad7d02827db6644468305afc4fbd2`。真实job=`8da3174da770`/unit=`ep8187-f1808-f2229-r001-a01`/attempt=1/seed43由terminal与外部binding核实，不在原receipt中伪补。新正式接线的目标正是消除这段事后join缺口。
