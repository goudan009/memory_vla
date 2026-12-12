# 推理生命周期修复 2026-12-12

用户要求自动评估不保留常驻服务、不增加额外资源锁。GR00T 诊断及 ACT 默认 temporary；联合启动统一 temporary（复用已有显式手动服务不改变其身份）；ACT 远程保存 evaluation_owned；现有 reaper 遍历 ACT，单后端异常不阻塞其他后端；显式 temporary 诊断结束后可回收，活动诊断及排队依赖保留。明确手工指定 persistent 仍支持。未修改本地未提交的 auto_evaluation 文件。旧四个空闲服务 5580/5581/5582/5596 已用原生 stop 关闭。GPU2/3 仍有未登记占用，需核实，不按利用率杀进程。

回归：修复前 native inference launch 11/16，通过数不足是5个既有纯生命周期测试 fixture 未显式关闭后来默认开启的 L2/L3；修复分支组合测试55/60，同样5个失败。仅在该测试 fixture 明确 native_diagnostics=False，不修改科研生产默认诊断规则。
