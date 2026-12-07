# MCP 派发与续接的 Codex 网络权限

本说明针对 CloudCLI 1.37.9、其内置 Codex SDK / CLI 0.166.0。
只讨论权限配置；不改变 MCP 身份校验、固定项目、请求幂等或科研作业。

## 实际调用链与配置优先级

`workbench/mcp/cloudcli_client.py` 的 `create_agent` 和 `send_message`
都使用 `_chat_options()`，显式发送 `permissionMode=acceptEdits`。
CloudCLI WebSocket 将消息 options 交给 Codex provider；普通聊天走 SDK
的 `startThread` / `resumeThread`，最终每轮重新启动 `codex exec`。
CloudCLI 的 app-server 客户端主要用于 fork / side-question，普通聊天
并不通过它的 `turn/start` 设置权限。

Provider 把 `acceptEdits` 映射为 `workspace-write` 和 `approvalPolicy=never`。
SDK 将其转换为 `--sandbox workspace-write` 及
`--config 'approval_policy="never"'`，新建与续接都如此。
Provider 没有转发 `networkAccessEnabled`、命名 permissions profile
或任意 Codex config。SDK 只有在 `networkAccessEnabled` 非 undefined 时
才显式设置 `sandbox_workspace_write.network_access`。

因此，每次消息**重选 sandbox，但没有显式传 network_access=false**。
工作区写入模式的网络默认值是 false；未持久配置时，每次都会重新得到禁网沙箱。
UI 临时更换权限不能代替下一轮启动时读取的宿主配置。

配置的通常覆盖顺序为：CLI/session overrides → 所选配置 profile →
受信任项目 `.codex/config.toml` → 用户 `~/.codex/config.toml` →
系统配置 → 默认值。管理员 requirements 另行约束可选权限；不能通过
项目配置或 CLI 放宽管理员限制。MCP 的 `MEMORY_VLA_CODEX_CONFIG`
仅决定它读取的模型与 reasoning effort，**不会**改变 CloudCLI 子进程
使用的 `CODEX_HOME` 或 Codex 权限配置。

应检查安装后的 `dist-server/.../codex-runtime.provider.js`，不能只看
仓库或安装包的 TypeScript：本次发现两者的 `default` 分支不同，安装的
运行文件已被本机历史修改为 `danger-full-access`。不得删除
`permissionMode` 或改用 `default` 来解决问题，也不得改用
`bypassPermissions`。现有 `acceptEdits` 必须保留。

## 网络开关、地址白名单和端口限制

以下是不同的权限能力，不能互相替代：

| 设置 | 作用和限制 |
| --- | --- |
| `[sandbox_workspace_write] network_access = true` | 允许命令联网；单独使用是全网络开关，不是白名单 |
| `default_permissions` / `[permissions.<name>]` | 命名权限 profile；不能与 CloudCLI 显式传入的旧式 `--sandbox` 直接叠加 |
| `features.network_proxy` 或管理员 `[network_proxy]`（兼容别名 `[experimental_network]`） | 启用代理约束；只有启用代理时，网络 domains 规则才构成过滤 |
| `network_proxy.domains` / profile 的 `network.domains` | 主机名/IP 的 allow/deny；规则规范化会去掉端口，不提供目标端口 ACL |
| `http_port` / `socks_port` | 代理监听端口，不是获准访问的目标端口 |

单独把 `network_access` 改为 true，或写入 `"127.0.0.1:8765" = "allow"`，
均不能满足“只允许工作台 8765 和已登记 A100 SSH”的要求。后一个写法不能
据此宣称已经限制端口。`allow_local_binding=true` 还会扩大本地连接能力，
不能当作精确的工作台授权。SSH 也不会自动遵循 HTTP_PROXY；有代理时必须
通过经管理员配置的受支持 SOCKS 路径验收，不能把 HTTP 成功等同于 SSH 成功。

## 宿主管理员交接

当前 Agent 不应修改自己的权限配置来获取原本被拒绝的联网能力。
需要授权时由宿主管理员在会话外操作，且不要重启整机或 CloudCLI：

1. 检查运行 CloudCLI 的用户与其 `CODEX_HOME`。本机默认用户配置是
   `/home/1024201092WYH/.codex/config.toml`；项目覆盖文件是
   `/nvme3/projects/memory_vla/.codex/config.toml`；系统 requirements
   是 `/etc/codex/requirements.toml`。不要修改 JWT、密码或签名密钥。
2. 用已有宿主管理权限机制为命令沙箱建立精确目的地约束：
   `127.0.0.1:8765/TCP` 和 `configs/workbench_devices.json` 中已登记的
   A100 SSH 地址及解析后的端口；拒绝其他目的地。本版 Codex 的主机规则
   自身无法表达这项端口限制。若现有管理员机制不能表达，不应部署更宽的
   主机白名单冒充完成，也不应新增调度系统或取消沙箱。
3. 只有精确目的地约束已经生效后，管理员才能在**项目范围**的
   `.codex/config.toml` 合并 `[sandbox_workspace_write] network_access=true`，
   保留 `sandbox_mode="workspace-write"`、`approval_policy="never"` 和现有
   项目写入范围。启用正式网络代理时保持 `allow_upstream_proxy=false`、
   `allow_local_binding=false`，不授予任意 Unix socket；主机 allow 规则只含
   127.0.0.1 与已登记的 A100 地址。代理规则只是主机层限制，不能代替第2步。
4. 若使用管理员 requirements，其正式字段是
   `[network_proxy] enabled=true`、`managed_allowed_domains_only=true`，
   以及 `[network_proxy.domains]` 的精确地址 allow 项；不可同时使用
   `domains` 与旧 `allowed_domains` / `denied_domains`。这些要求是系统范围，
   会影响其他后续 Codex 会话，必须先评估范围；不能仅为本项目直接套用。
   此处不提供默认启用文件，避免在没有端口约束时开放所有本地端口。
5. 不要在此链路仅添加命名 profile：CloudCLI 每轮仍发送 `--sandbox`，
   旧配置优先。强制 profile 的管理员要求可能使该客户端拒绝启动；这不是
   已验收的兼容方案。当前 provider 没有受支持的每会话网络/profile UI/API
   转发入口；增加任意 `options.networkAccessEnabled` 并不会被它使用。

## 重载、验收与回滚

Codex exec 每轮新建进程，正常的持久配置在**下一轮**读取；不要求重启
8765、CloudCLI、MCP 或任何训练/评估进程。运行中的 turn 不会被本次配置
自动更新。若管理员所用宿主授权机制要求重新建立会话，应只重连指定测试
会话，不能重启 CloudCLI 中断其他用户。

用户禁止创建新 Agent 时，只使用已有、明确授权、空闲的测试会话。
不得向科研会话注入诊断任务。先核对会话归属、空闲状态和当前权限；
仅在获得管理员授权后，通过 MCP `send_message` 发送一次只读检查，再
追加一次相同检查，确认每次真实执行的命令、退出码、HTTP 状态及 SSH
响应。HTTP 使用 `GET /api/research-graph`；SSH 使用已登记目标执行 `true`，
`BatchMode=yes`、`StrictHostKeyChecking=yes`，不写远端文件、不使用 GPU。
若要求新建验收而不允许创建 Agent，必须标明该项未执行。

同时验证未登记地址、其他本地端口被策略拒绝；在出现一次 EPERM 后停止
同样的连接重试。文字回复、mock 或 HTTP 单项成功都不能证明联网验收通过。
当前会话无法创建 socket 时，不能通过另一个进程管理器、MCP、SSH 或服务
代执行诊断命令来绕过限制。

回滚只由管理员恢复修改前的那份项目/requirements/宿主规则，并在下一轮
重读；不要覆盖整个用户配置。MCP 保持 `acceptEdits`，不需要代码回滚或
停止科研作业。修改前保存受限权限备份，回滚后再次确认有效沙箱为
`workspace-write`，不能回退到历史 `default` 的无沙箱分支。

## 官方依据

- [Permissions](https://learn.chatgpt.com/docs/permissions)：新旧权限模型优先级、代理启用与主机规则规范化。
- [Configuration Reference](https://learn.chatgpt.com/docs/config-file/config-reference)：网络开关与管理员网络约束。
- [Configuration JSON Schema](https://learn.chatgpt.com/docs/config-schema.json)：`features.network_proxy` 接受 boolean 或配置表。
- [App Server](https://learn.chatgpt.com/docs/app-server)：命名 permissions 与 sandbox 参数互斥。

官方当前文档描述产品能力；安装版本的 schema 和实际 provider/SDK
决定本机可用字段。不能用最新文档代替真实连通测试。
