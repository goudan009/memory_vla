# 移动双臂全身动作学习的任务优先级运动学方法

# Task-Priority Kinematics for Learning Whole-Body Mobile Bimanual Actions

## 摘要

移动双臂机器人的底盘、躯干和双臂可形成不同构型以实现相同的双手位置，但这些构型支持后续操作运动的能力并不相同。本文提出一种面向视觉语言动作策略的任务优先级学习方法，将首要的末端位置监督与次要的构型选择分开。方法对原生全身动作块的物理解码求导，建立动作序列到双手位置序列的雅可比；再将示教方向速度需求的下降方向投影到该雅可比的零空间，并用受限局部优化处理关节边界。解析结果表明，在可行、可微处，由投影或受限优化得到的非零更新方向使速度代价一阶下降，而不引起双手位置的一阶变化。该结论适用于动作输出空间，不构成共享参数更新、接触执行或闭环成功的保证。

**关键词**　移动操作；双臂机器人；全身动作学习；任务优先级；冗余运动学

## Abstract

A mobile bimanual robot can attain the same hand positions with different whole-body configurations, but those configurations differ in their ability to support subsequent motion. We propose a task-priority learning method that separates hand-position supervision from configuration selection in a vision-language-action policy. We differentiate the native action decoder to obtain a Jacobian from the action chunk to the sequence of hand positions. The secondary objective measures the actuator speed capacity needed to realize demonstrated motion directions. We project its descent direction into the Jacobian null space and incorporate joint limits through a constrained local problem. At a feasible, differentiable point, the resulting projected or constrained update, when nonzero, gives strict first-order descent of the secondary objective without moving the hands to first order. This result holds in action-output space; it does not establish preservation under shared-parameter updates or improved closed-loop performance.

**Index Terms**: Mobile manipulation; bimanual robots; whole-body action learning; task priority; redundant kinematics.

## I. 引言

拉开柜门时，移动双臂机器人既可以停在稍远处，向前伸臂握住把手，也可以靠近柜门，屈肘握住同一把手（图 1）。即使手沿相同的轨迹、以相同的速度拉动把手，两种构型对底盘和机械臂的速度要求也可能相差很大 [8]。当门把手沿圆弧运动时，一种构型可能使某个关节很快接近限速，另一种构型却仍能为同一方向的运动保留充足的速度余量。

![图 1　开门时的两种全身构型（图片占位）](figures/intro-fig1-placeholder.svg)

视觉语言动作（VLA）策略每次预测一个包含多步指令的动作块，已能在长时域操作中实现高频控制 [1], [12]。从较为成熟的固定基座操作扩展到移动双臂操作时，底盘的移动进一步增加了实现同一双手轨迹的方式。每条示教只记录了其中一种，而全身策略在一次预测中就要同时决定双手如何运动，以及底盘与双臂如何配合。

现有研究从动作生成和执行两个阶段利用运动学冗余。在生成阶段，策略可以显式表示末端位置与姿态未能确定的自由度 [2]，也可以利用示教中的可操作度引导双臂动作生成 [4]。在执行阶段，全身控制器将期望的末端运动分配给底盘和机械臂 [3], [5]，并通过任务优先级和关节边界约束次要运动 [6], [7]。当策略直接输出全身动作块时，构型与双手轨迹由同一组动作共同决定。这就提出了一个训练中的问题：如何利用冗余自由度为后续操作保留速度余量，同时尽量不改变策略已经预测准确的双手轨迹？

一种直接的做法是在双手位置损失中加入构型代价。然而，即使预测的抓取位置已与把手重合，优化构型时对底盘位置的微调仍可能使手偏离把手。更重要的是，动作块起始时刻的一次底盘转向会改变后续各时刻机械臂基座相对于柜门的朝向。即便机械臂补偿了当下的手位偏差，后续轨迹仍可能偏离。因此，构型调整需要同时考虑整个动作块内的双手位置。

为此，本文提出 PACE（暂用名），将运动学任务优先级引入全身动作块的训练（图 2）。位置监督引导双手沿示教轨迹运动，构型优化则只沿整段双手位置一阶不变的方向调整底盘与双臂的配合，使机器人以更低的驱动速度占比实现示教中的后续运动。PACE 仅在训练时调整动作块，可沿用 [VLA 骨干] 的网络结构与推理流程。

![图 2　PACE 的训练流程（图片占位）](figures/intro-fig2-placeholder.svg)

我们在 [两台] 移动双臂机器人上开展 [N] 项真实操作任务，将 PACE 与 [基线] 进行比较。相较于仅使用位置监督的策略，PACE 的 [主指标] 提升 [XX%]，同时双手位置跟踪误差未增大。在 [示教噪声／动作块长度变化] 条件下，该改进仍然保持。仅使用 [五次] 示教，策略即可泛化至 [未见构型／物体位置改变]。

本文的主要贡献如下：

1. 提出面向全身动作块的任务优先级训练方法，将双手轨迹跟踪设为主任务，利用剩余自由度降低后续操作对驱动速度的需求。
2. 建立从底盘与双臂动作到整段双手位置的运动学映射，证明在可行、可微条件下，所求非零局部更新可使速度代价一阶下降，同时保持动作输出对应的双手位置一阶不变。
3. 通过跨机器人、跨任务的实机实验，评估构型调整对双手跟踪精度与连续操作性能的影响。代码公开于 [链接]。

## II. 相关工作

**冗余表示与操作策略。** 冗余感知动作空间在策略输出中保留任务空间未决定的自由度 [2]；移动操作中的全身控制则对底盘与手臂联合求解 [3]。ManiDP 从示教中提取可操作度特征并据此生成双臂动作 [4]；M4Diffuser 在部署时以考虑可操作度的二次规划控制器跟踪学习到的末端目标 [5]。与这些路径不同，本文保留既有策略的动作表示和执行接口，将构型选择置于训练时的辅助更新中。

**运动学任务优先级。** 冗余控制以主任务雅可比的零空间容纳次任务 [6]，还可把驱动和关节硬边界纳入求解 [7]。沿给定任务方向的速度能力由局部可行速度集合确定，不等同于无指定方向的可操作度 [8]。本文沿用这些运动学原理，但将约束作用于策略的离散动作序列，而非实时控制器中的单时刻关节速度。

**多目标梯度更新。** 通用梯度冲突方法 PCGrad [9] 对标量损失间方向冲突作投影。两种方法保护的对象不同。对于位置平方误差，若预测恰好对齐目标，其梯度为零，此时损失的梯度方向不能区分会移动双手和不会移动双手的更新。本文直接约束位置映射的微分，因而该约束在预测误差恰为零时仍具物理含义。

## III. 问题建模

### A. 解码后的全身动作与任务坐标

给定图像、语言指令和当前本体状态 $q_0$，具有流匹配动作头的 GR00T N1.7 策略 [10] 预测归一化动作块。令 $z$ 表示在固定度量下尺度化的有效动作坐标，$a(z)$ 为对应的归一化动作，$D$ 为沿用部署语义的物理解码。于是第 $k$ 帧的全身构型为 $\widehat q_k=D(q_0,a(z))_k$。相对关节目标以当前观测状态为锚，底盘本体系速度在 $SE(2)$ 上逐步积分。在采用的 23 维动作中，两夹爪分量沿用原控制语义，不参与次任务的冗余分配。

以世界坐标系中的双手位置 $p(q)=[p_L(q)^\top,p_R(q)^\top]^\top$ 为任务坐标。将有效前缀的双手位置堆叠，得到

$$
P(z)=\operatorname{col}_{k}\,p\bigl(D(q_0,a(z))_k\bigr),\qquad
B=\left.\frac{\partial P}{\partial z}\right|_{z_0}.
\tag{1}
$$

若 $z_i$ 为第 $i$ 帧的有效动作坐标，则第 $(k,i)$ 个块为 $B_{ki}=(\partial p/\partial q)|_{\widehat q_k}\,(\partial\widehat q_k/\partial z_i)|_{z_0}$。第 $i$ 帧的底盘动作通过积分影响后续帧，因此 $k>i$ 的块不必为零。在单帧雅可比上分别投影会丢失这些项。欧氏投影是在固定尺度下定义的；不同单位或动作范围若未明确重尺度，会改变所取的最陡方向。

### B. 主任务：示教末端位置监督

设 $A^*$ 为归一化的专家动作块，$\epsilon$ 为噪声，$\tau$ 为流匹配时间。预测的流速度为 $w_\theta$，对干净动作块的估计与原生损失为

$$
\begin{aligned}
A_\tau&=(1-\tau)\epsilon+\tau A^*,\qquad
\widehat A=A_\tau+(1-\tau)w_\theta,\\
L_{\mathrm{FM}}&=\mathbb E\bigl\|w_\theta-(A^*-\epsilon)\bigr\|^2.
\end{aligned}
\tag{2}
$$

在同一物理动作语义下分别解码 $\widehat A$ 和 $A^*$，得到预测构型与示教末端位置 $p^*_{nk}$。令 $n$ 为样本索引、$m_{nk}$ 为有效帧掩码、$\ell_p=1~\mathrm m$，位置损失为

$$
L_{\mathrm{FK}}
=\frac{\sum_{n,k}m_{nk}\tau_n^2\,\|p(\widehat q_{nk})-p^*_{nk}\|^2}
{2\ell_p^2\,\max(1,\sum_{n,k}m_{nk})}.
\tag{3}
$$

分母中的因子 $2$ 使两手等权。基准学习目标 $L_0=L_{\mathrm{FM}}+\lambda_f L_{\mathrm{FK}}$ 同时学习原有动作语义与双手定位；手腕姿态和夹爪开度不属于式 (1) 中被保护的位置分量。

### C. 次任务：给定方向的速度能力

设独立驱动速度为 $u$，驱动映射 $\dot q=S(q)u$ 对应双手雅可比 $J(q)=(\partial p/\partial q)S(q)$。用 $b_i^\pm(q)$ 表示可用正、反速度。在直接对应关节坐标的驱动上，$b_i^\pm$ 取额定速度及保持时间 $T$ 内可用行程所允许速度的较小值，即
$b_i^+=\min(u^+_{i,\max},(q_{i,\max}-q_i)/T)$，
$b_i^-=\min(u^-_{i,\max},(q_i-q_{i,\min})/T)$；底盘使用自身驱动边界。

给定示教双手速度 $v^*$，定义达到该速度所需的最小共同边界缩放因子

$$
\rho(q,v^*)=\min_{\rho\ge0,\;u}\bigl\{\rho:
             J(q)u=v^*,\
             -\rho b^-(q)\le u\le\rho b^+(q)\bigr\}.
\tag{4}
$$

$u$ 可正可负。若方向可达且 $v^*\ne0$，$\rho$ 是需求速率与同方向最大可达速率之比；$\rho<1$ 表示留有余量，$\rho>1$ 表示原物理边界无法满足速度需求。不可达不等于零需求；零需求时 $\rho=0$，但不提供方向性证据。该量刻画在给定构型处的运动学能力，并非电机的实测速率、接触可行性或一段轨迹的整体可达性。

在有效窗口集合 $\mathcal D$ 上，用未来 $K$ 个示教速度评价每个预测构型；目标为

$$
L_{\mathrm{vel}}
=\frac{1}{\max(1,|\mathcal D|)}
\sum_{n\in\mathcal D}
 \frac{\tau_n^2}{HK}
 \sum_{k=1}^{H}\sum_{j=0}^{K-1}
 \rho(\widehat q_{nk}, v^*_{n,k+j}).
\tag{5}
$$

速度参考由同一示教的连续实测本体状态经 FK 差分得到，即 $v_t^*=[p(q^{\mathrm{obs}}_{t+1})-p(q^{\mathrm{obs}}_t)]/\Delta t$；它与式 (3) 的示教动作解码位置不同。该参考在训练时固定，从而不能靠降低策略自身的预测速度改善该目标。式 (5) 定义完整组合上的代价；实现可对有效组合抽样。越限状态、不可达方向和等式松弛的结果需区分，不能通过数值截断把不可达伪装成高裕度。部署不读取未来示教。

## IV. 任务优先级学习

### A. 动作块的局部更新

在基准目标 $L_0$ 外加入 $\lambda_v L_{\mathrm{vel}}$。若采用简单加权，记 $g_v=\nabla_z(\lambda_v L_{\mathrm{vel}})$，则附加更新对位置序列的一阶影响与 $-Bg_v$ 成正比；减小正的 $\lambda_v$ 只能缩小该分量，不能令它必然为零。为此，将次任务更新定义为距其原下降方向最近、同时满足一阶位置保持的方向：

$$
d_v=\arg\min_{d:\,Bd=0}\tfrac12\|d+g_v\|^2
    =-\Pi g_v,\qquad \Pi=I-B^\dagger B .
\tag{6}
$$

**命题 1（局部位置保持与速度代价下降）。** 在 $P$ 可微、速度代价在当前合法构型处可微且使用精确伪逆时，有 $Bd_v=0$ 及
$g_v^\top d_v=-\|\Pi g_v\|^2$；若 $\Pi g_v\ne0$，则次任务方向导数严格为负。

**证明。** 由于 $\Pi$ 是到 $\ker B$ 的对称幂等投影，$B\Pi=0$，且 $g_v^\top\Pi g_v=(\Pi g_v)^\top(\Pi g_v)$。对位置映射作局部展开即得 $P(z+\eta d_v)=P(z)+o(\eta)$；若 $P$ 二阶连续可微，余项为 $O(\eta^2\|d_v\|^2)$。$\square$

这一结果分离了“移动双手”和“改变构型”两种更新。它保持的是当前预测的双手位置，不会把已经偏离目标的手自动移回目标；该修正仍由基准目标承担。若没有可用冗余，或速度梯度不含零空间分量，次任务更新为零。数值上的截断伪逆与阻尼近似应以 $\|Bd_v\|$ 衡量位置泄漏，不能直接引用精确投影的等式。

### B. 关节边界下的局部调整

即使 $Bd_v=0$，更新仍可能越过一条关节边界。令 $C d\le h$ 为解码后的动作、关节位置和速度边界的局部线性约束，$\Delta$ 为局部步幅上界，定义

$$
d^*=\arg\min_d\tfrac12\|d+g_v\|^2
\quad\text{s.t.}\quad
Bd=0,\quad C d\le h,\quad\|d\|_\infty\le\Delta .
\tag{7}
$$

在合法的线性化起点，零方向可行；比较 $d^*$ 与零方向的目标值即得 $g_v^\top d^*\le-\|d^*\|^2/2$。因此只要解非零，仍可保持位置一阶不变并获得严格的次任务下降方向。对有限步 $\alpha d^*$（$0<\alpha\le1$），接受判定基于重新解码后的非线性 FK、关节边界与方向代价；违反公差时减小 $\alpha$，没有满足条件的步长时跳过。速度多面体活跃集切换可能使代价不可微，此时上述方向导数结论不能直接套用。

### C. 更新在网络中的传递

令 $s=\Pi g_v$，采用受限问题时令 $s$ 为实际接受方向的负值（无需回溯时为 $-d^*$）。训练保留 $L_0$ 的反传，并用不再对 $s$ 求导的代理项 $\langle z,\operatorname{sg}(s)\rangle$ 传递次任务更新：

$$
\nabla_\theta L_{\mathrm{update}}
=\nabla_\theta L_0+
  \left(\frac{\partial z}{\partial\theta}\right)^\top s .
\tag{8}
$$

代理项定义的是回传向量，其值不应解释为速度代价。即便在单样本普通梯度下降下，令 $G=\partial z/\partial\theta$，次任务的参数更新引起的局部输出变化也为 $-\eta GG^\top s+o(\eta)$，而不是 $-\eta s$。因此 $Bs=0$ 并不蕴含 $BGG^\top s=0$。批次耦合及优化器预条件可以进一步改变作用方向。命题 1 是输出更新的性质，不等同于训练过程对每个样本实行了严格的位置等式约束；推理仍采用原策略生成并执行动作块。

## V. 证据与适用范围

既有加权策略在 BEHAVIOR-1K [11] 仿真中的固定起点对照，以及位置监督与速度监督的局部梯度竞争，均记于[补充材料](../traceability/paper1-ref001-diagnostics.md)。这些观察仅用于说明操作表现和构型能力应分别考察，不构成本文方法的验证。

构型能力与闭环操作准确性是不同的证据层次。本文证明附加的动作空间更新在局部不改变预测手位的一阶项；它不约束执行后的真实手位，也不约束腕部方向、夹爪时序、碰撞和接触。方向速度能力是构型的瞬时性质，不能由此推断扰动后能否恢复或完成全任务。当前观察来自固定起点的仿真，尚不能外推至独立场景、其他任务或真实机器人；新方法的闭环性能尚无实测结论。

## VI. 结论

移动双臂的全身冗余使当前定位与后续运动能力可以在动作空间中进行局部分解。通过对原生动作解码求导，本文将双手位置序列确立为次任务更新的一阶不变量，并给出关节边界下保持同一优先级的受限形式。该结论精确说明冗余可在何处用于改善方向速度能力，以及何时不存在有效的局部改善方向。它成立于动作输出空间；共享参数学习和接触执行并不自动继承局部保持性质。

## 参考文献

[1] T. Z. Zhao, V. Kumar, S. Levine, and C. Finn, “[Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://www.roboticsproceedings.org/rss19/p016.html),” Robotics: Science and Systems, 2023.

[2] P. Mazzaglia, N. Backshall, X. Ma, and S. James, “[Redundancy-aware Action Spaces for Robot Learning](https://doi.org/10.1109/LRA.2024.3416074),” IEEE Robotics and Automation Letters, 9(8), 6912–6919, 2024.

[3] J. Haviland, N. Sünderhauf, and P. Corke, “[A Holistic Approach to Reactive Mobile Manipulation](https://doi.org/10.1109/LRA.2022.3146554),” IEEE Robotics and Automation Letters, 2022.

[4] Z. Li et al., “[ManiDP: Manipulability-Aware Diffusion Policy for Posture-Dependent Bimanual Manipulation](https://arxiv.org/abs/2510.23016),” IEEE/RSJ International Conference on Intelligent Robots and Systems, 2025.

[5] J. Dong et al., “[M4Diffuser: Multi-View Diffusion Policy with Manipulability-Aware Control for Robust Mobile Manipulation](https://arxiv.org/abs/2509.14980),” arXiv:2509.14980, 2025.

[6] Y. Nakamura, H. Hanafusa, and T. Yoshikawa, “[Task-Priority Based Redundancy Control of Robot Manipulators](https://doi.org/10.1177/027836498700600201),” International Journal of Robotics Research, 1987.

[7] F. Flacco and A. De Luca, “[Fast Redundancy Resolution for High-Dimensional Robots Executing Prioritized Tasks Under Hard Bounds in the Joint Space](https://doi.org/10.1109/IROS.2013.6696708),” IEEE/RSJ International Conference on Intelligent Robots and Systems, 2013.

[8] S. Stradovnik and A. Hace, “[Task-Oriented Evaluation of the Feasible Kinematic Directional Capabilities for Robot Machining](https://doi.org/10.3390/s22114267),” Sensors, 22(11), 4267, 2022.

[9] T. Yu, S. Kumar, A. Gupta, S. Levine, K. Hausman, and C. Finn, “[Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html),” Advances in Neural Information Processing Systems, 2020.

[10] NVIDIA, “[Isaac GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T),” model and software release, 2026.

[11] C. Li et al., “[BEHAVIOR-1K: A Benchmark for Embodied AI with 1,000 Everyday Activities and Realistic Simulation](https://proceedings.mlr.press/v205/li23a.html),” Proceedings of the Conference on Robot Learning, PMLR 205, 80–93, 2023.

[12] K. Black et al., “[π0: A Vision-Language-Action Flow Model for General Robot Control](https://www.physicalintelligence.company/download/pi0.pdf),” arXiv:2410.24164, 2024.
