# 共用阶段选择器与请求协议（开发交接）

本次只提交可复用组件和严格请求解析，不修改现有 dashboard/result_viewer，不注册路由、不开放真实阶段启动。当前训练和评估 adapter 都有参数白名单，stage_selection 未登记时会明确拒绝。不能在上线前直接加入白名单而不落实 worker 过滤/状态恢复。

## 组件
workbench/ui/stage_selector.js 和 stage_selector.css 为无第三方依赖的共用模块。mount(root, options, kind, onChange) 返回 inspect/getState/dispatch/dispose；options 来自真实 registry.options()，另附由后端核验的 stage_capabilities（train/eval/train_skill_language/eval_skill_language，未提供视为 false）。kind 为 train 或 eval。全选+任务语言+连续返回 native_full，selection=null，前端不发送新字段；部分选择在能力未验收时只允许预览，不允许提交。非连续 eval 自动切换独立模式；训练可任意组合。使用 textContent，不拼接标签 HTML。

## 后端
benchmarks/b1k2026/stages/request.py resolve_stage_request 使用可信任务/设备 registry 和真实执行验收标记，拒绝未知字段、过期 SHA、跨任务、非法组合及未验收执行。全选原任务返回 None；部分选择返回 Selection。它不验证实际快照、数据 split 或 action offsets；训练/eval adapter 还须核验这些依赖，记录实际请求及产物摘要。preview/start 都必须调用，不允许只前端校验。远端同步及 resume source hash 必须纳入新模块。

## 待接线
按 workbench_adapters.js 的现有共用适配器组织，不另开端口或页面。使用真实 task_id/device 对应 registry options；核对公共静态资源白名单、缓存版本和旧兼容路径。训练 dashboard.js、result_viewer.html 在任务选择后 mount；切换任务/设备/benchmark dispose，取消旧预检和异步请求，若无 registry 保持原完整任务。阶段请求只能在 adapter 和 worker 已实现后进入 preview/start。结果页与原有回合录像复用。
测试：node tests/test_workbench_stage_selector.cjs；python -m unittest discover -s tests -p 'test_b1k2026_stage*.py'。真实浏览器/工作台、远端 worker 验收待本地 Agent。不要为 UI 测试启动真实训练。
