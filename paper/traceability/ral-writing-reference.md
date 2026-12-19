# Paper 3：RA-L 写作体例参考

这些论文用于参考呈现方式，不用于替本文主张提供实验结果。

| 已发表的 RA-L 论文 | 借鉴的结构 | Paper 3 的界限 |
|---|---|---|
| [Haviland、Sünderhauf、Corke，A Holistic Approach to Reactive Mobile Manipulation，2022](https://doi.org/10.1109/LRA.2022.3146554) | 从全身运动学建模到控制律，再分级验证局部行为与连续操作 | 本文方法是训练更新，不是一个已验证的推理控制器 |
| [Mazzaglia 等，Redundancy-Aware Action Spaces for Robot Learning，2024](https://doi.org/10.1109/LRA.2024.3416074) | 从相同末端任务对应不同机器人构型的问题切入；区别方法和验证 | 本文保留动作接口，改变训练更新，不声称首创冗余动作表示 |
| [Azulay 等，Visuotactile-Based Learning for Insertion With Compliant Hands，2025](https://doi.org/10.1109/LRA.2025.3549657) | 分开报告传感消融和真机实验，逐项支持不同主张 | 现有触觉用于诊断，并没有作为本方法输入或形成真机实证 |

RA-L 的[作者说明](https://www.ieee-ras.org/publications/ra-l/ra-l-information-for-authors/)给出双栏六页的常规篇幅（含图及参考文献），摘要下要求 2–5 个关键词；[投稿流程](https://www.ieee-ras.org/publications/ra-l/submission-procedures/)对 PaperCept 输入的摘要限制为 1,200 字符。本次围绕问题、方法、已有证据与边界压缩英语摘要。当前为科研工作稿，还不是经英文双栏排版并验收过的投稿文件。

旧策略的固定起点配对结果和梯度诊断收在[补充材料](paper1-ref001-diagnostics.md)，具体评估 ID 仍在[证据登记](manifest.json)。它们说明为什么要研究任务优先级，不是所提方法已经取得闭环收益的证据。待验证实验只在工作台计划中审批，不写进论文结果。
