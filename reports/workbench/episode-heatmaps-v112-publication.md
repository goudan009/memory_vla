# V112：λ0十态首帧热图实际发布

状态：完成所有符合独立观测证据的首帧发布；后续36个tick因缺证据不发布。类别：工程；主题沿用工作台结果诊断发布。没有新Agent/GPU/训练/推理/闭环，没有重载8765，没有Git写操作。

## 用户现在可见

刷新结果页，选择 **λ0十态批次** `v01-train001-20k-lambda0-three-v102` 的实际回合，展开诊断区，向下看距离/抬升曲线下的 **“视觉 / 残差关键帧”**。下拉可选真实右臂/左臂/全局Query。不是给V0.0或原λ1回合配图；这些条件没有绑定归档时继续明确显示未发布。

新增 **30张PNG**，覆盖 **10个真实回合的tick0**；V111旧图保持原SHA，线上合计 **31张PNG**。每张是三相机RGB、semantic attention、semantic+geometry、两者差分的组合图，不是30个独立观测或30个独立实验。所有V112图共享概率色标0–0.08171144127845764，差分共享±0.0005798265337944031；不按每图归一化。Query来自真实NPZ node_names：`link:right_arm_link7`、`link:left_arm_link7`、`global`，不称为TCP、物理接触或因果像素归因。图内及界面标签明确 **λ0有效残差关闭**。

## 逐回合结果

|source|实际source job|真实unit|attempt/seed|新增/线上PNG|未发布tick及原因|
|---|---|---|---|---|---|
|8182|2dddb45f6bd5|env01-ep8182-f1712-f2189-r001-a01|2 / 42|3 / 3|60/180/360/720：缺独立模拟端观测绑定|
|8188|2dddb45f6bd5|env02-ep8188-f891-f1133-r001-a01|2 / 43|3 / 3|60/180/360：同上|
|8187|8da3174da770|ep8187-f1808-f2229-r001-a01|1 / 43|3 / 4，含V111原图|60/180/360/720：同上|
|8181|114749c1dc03|env01-ep8181-f1506-f1849-r001-a01|1 / 42|3 / 3|60/180/360：同上|
|8186|114749c1dc03|env02-ep8186-f1608-f2093-r001-a01|1 / 43|3 / 3|60/180/360/720：同上|
|8190|ea9d153f9261|ep8190-f1267-f1642-r001-a01|1 / 42|3 / 3|60/180/360/720：同上|
|8191|7900866c3b9f|env01-ep8191-f1332-f1761-r001-a01|1 / 42|3 / 3|60/180/360/720：同上|
|8192|7900866c3b9f|env02-ep8192-f1207-f1515-r001-a01|1 / 43|3 / 3|60/180/360：同上|
|8183|6b545287738e|ep8183-f1182-f1483-r001-a01|1 / 42|3 / 3|60/180/360：同上|
|8185|e4042735121f|ep8185-f1622-f2173-r001-a01|1 / 42|3 / 3|60/180/360/720：同上|

8182/8188严格发布在各自env/diagnostics/<unit>-retry002/；其他按实际env或单环境根。manifest身份逐字段取真实API/read返回，未把a01当attempt1。checkpoint统一SHA `925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da`；每条实际trace SHA等完整身份见 `diagnostics-v112/publication.json`。

## 独立校验与原子发布

复用V111规则，逐条重算两份core/extra transfer manifest指定的receipt/NPZ/raw大小及SHA、10条trace SHA；46个decision均验证完整raw observation SHA=receipt/meta、checkpoint/connection/tick/lambda、实际float32转换后的post-TE action=model_action(t)=step(t+1)、有效残差全零。10个首帧再分别核对实际`observation_refresh.after_rgb_sha256`三路RGBA与raw第一batch逐字节一致、terminal valid/source/unit/attempt/seed。不是仅信summary布尔字段。

36个后续tick虽有服务端完整观测SHA、真实raw/capture及动作一致，但所有这些trace仅tick0有独立模拟端RGB记录，没有逐tick obs/request_id；不能用连接计数或匹配动作推导执行观测。逐帧拒绝原因保存在 `audit.json` 和 `publication.json`，不伪补SHA。

每态重算真实原HDF5 SHA，读取其`data.attrs.config.env.action_frequency=30`与rendering_frequency=30；核对该env实际stage-native-spec中的stage_scene源码SHA及强制30Hz逻辑，manifest写相应control_hz_evidence，未用视频fps猜测。CPU使用已有venv及真实camera_attention/layout逆映射绘图，没有安装依赖/模拟/模型调用。

新目录pending校验后原子rename；8187已有目录先完整备份和SHA核验，既有PNG不覆盖，新PNG以no-clobber链接发布，最后同identity manifest原子replace。旧manifest与原PNG完整留在 `diagnostics-v112/backup/8da3174da770/ep8187-f1808-f2229-r001-a01/`。旧图SHA仍为 `9adf24a884b6e0bd927538d3f1b3267dd0c5193d79271c6a1ce260de97b64740`，V111旧图不参与V112统一色标声明。

48份原始job/terminal/trace/spec/bundle/transfer/summary/binding文件SHA前后完全相同。暂停2978a76a4f85记录与V111备份对比另见postflight。原日志、正式成绩、冻结源与模型都未改。

## 真实线上验收

- 10回合诊断真实API **200**，所有31张图片真实HTTP **200**且SHA匹配；不是拦截/fixture。
- 正式8765系统Firefox逐回合选择逻辑组内精确source job + stable native unit；全部 **31张PNG实际解码**，每张均用真实下拉控件选择。10份实际界面截图在 `diagnostics-v112/*-heatmap-live.png`；已人工查看8182截图，热图在曲线下方清晰呈现。
- 十段原视频均672×448真实解码、无媒体错误，Range1024字节全部 **206**。
- V0.0历史成员未串图，明确“未发布视觉”。B1K2025→LIBERO→B1K2026及普通刷新均 **0诊断请求**；点开才读取。
- CPU **12 passed / 0.93s**（8个本轮归档正负门禁回归 + 4个既有诊断测试）；含错误RGB/checkpoint/connection/执行动作/transfer SHA拒绝、后续tick动作匹配仍不发布、旧文件不变验证。compileall通过。
- 服务PID仍 **2155542**，active/running，NRestarts=0。本轮不需要且没有重载；没有控制外部GPU或提交任何实验。协作列表仅/root；本地既有作业/计划未发现另一V112发布任务，发布脚本也加独占锁与重复回执拒绝。

证据：`diagnostics-v112/publication.json`、`audit.json`、`live-browser.json`、`cpu-tests.xml`、`preflight.json`、`postflight.json`。新增脚本为 `scripts/publish_bound_episode_frames_v112.py`、`tests/workbench_episode_heatmaps_live_v112.py`、`tests/test_episode_heatmap_publication_v112.py`；生产server/HTML/模型/采集端源码零修改。

## 云端交接与剩余缺口

详细可行字段、精确函数行、最小代码片段见 [逐决策接线交接](episode-heatmaps-v112-handoff.md)。重点：现有 `__spatial_diagnostic__` 非空会误进paired首观测分支，正式闭环应使用独立元数据key在observer入口剥离，携带登记job/unit/attempt/seed/checkpoint/tick/request_id/full obs SHA，动作与step沿同request_id记录；封口后才算trace SHA写只读发布sidecar，避免自引用。没有自行接新启动选项或改采集框架。

未验收/未补造：36个后续tick、原λ1图、目标mask、精确录像帧同步。这里发布的是λ0残差关闭条件的真实观测attention，不证明抓取成功或方法增益。补λ1需后续获批采集与正式接线，不能将这些图挪过去。
