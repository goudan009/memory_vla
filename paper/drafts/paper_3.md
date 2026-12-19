# 面向移动双臂操作的任务优先级全身动作学习

# Task-Priority Learning of Whole-Body Actions for Mobile Bimanual Manipulation

## 摘要

移动双臂机器人可以用不同的底盘、躯干和手臂构型把双手放到相同的位置。然而，能抓住把手的构型未必还留有沿开门方向运动的余量。本文研究如何在学习全身动作时利用这种冗余，而不让后续运动需求牵动当前的双手目标。我们以动作块解码后的双手位置序列为主任务，以满足示教中后续双手速度所需的最小驱动速度比例为次任务。通过对完整动作解码链求导，将次任务的更新投影到主任务雅可比的零空间；接近关节边界时，改用受限局部优化。在可行、可微的构型处，沿投影更新方向，速度需求指标的一阶变化非正，且双手位置的一阶变化为零。这一性质针对单个动作块，不保证网络参数更新后仍有相同的保护，也不等同于接触成功。对未使用投影的策略进行的离线诊断发现，两种监督有时给出相反的更新方向。所提方法在闭环操作中的收益仍待验证。

**关键词**　移动操作；双臂操作；模仿学习；运动学；视觉语言动作策略

## Abstract

Mobile bimanual robots can reach the same hand positions in configurations that differ in how readily they support the next motion. We study how to exploit this redundancy without displacing the current hand targets of a vision-language-action policy. The primary task is the hand-position sequence decoded from an action chunk. The secondary objective is the minimum common scaling of actuator speed bounds needed to reproduce subsequent demonstrated hand velocities. We project its update into the null space of the chunk-to-position Jacobian and use a constrained local problem near joint limits. At a feasible, differentiable point, this update preserves hand positions to first order and has a nonpositive directional derivative for the secondary objective. Offline diagnostics of an unprojected policy reveal locally opposing objective gradients. The analytical result concerns action outputs: it does not guarantee preservation after a shared-parameter update or establish a closed-loop benefit.

**Index Terms**: Mobile manipulation; bimanual manipulation; imitation learning; kinematics; vision-language-action policies.

## I. 引言

移动双臂机器人伸手抓住柜门把手时，可以把底盘移近、手臂收回，也可以把底盘停远、手臂伸直。在两种构型下，双手的位置可以相同；沿门开启方向继续拉动时，关节速度和剩余行程却可能截然不同。只比较示教动作和预测动作的逐维误差，无法直接区分“手没有到达把手”和“手到达了把手，但构型不适合继续拉动”。这两种误差对连续操作的影响不同。

位置正向运动学（forward kinematics, FK）提供了第一个问题的监督：它把底盘、躯干和双臂的联合偏差换算为双手的空间偏差。第二个问题需要不同的量，即给定构型 *沿下一段操作方向* 还能产生多大的双手速度。直接把两个指标相加并不能规定优先次序：为了增加沿拉门方向的可用速度，模型可能把已经对准把手的手向外移。若速度改善只是用当前位置误差换来的，就没有真正利用冗余。

本文把任务优先级施加在视觉语言动作（VLA）策略输出的**整段物理动作**上，而不是在推理时另设控制器。主任务保留该动作块预测的双手位置序列，示教位置误差仍由 FK 损失修正；次任务只在主任务一阶不变的方向上优化后续速度能力。本文给出跨时间的投影构造及关节受限时的处理，推导其局部性质，并用未投影策略的闭环对照和梯度诊断说明为何要分别衡量操作精度与构型能力。后二者是方法动机，不是所提方法的性能结果。

## II. 相关工作

**动作块与冗余构型。** 动作块模仿学习从观测直接预测一段双臂动作 [1]。冗余感知动作空间则显式保留任务空间指令没有决定的姿态自由度 [2]。在移动操作中，将基座和机械臂纳入同一个优化问题，可以避免分别决定两者运动时丢失全身冗余 [3]。ManiDP 从示教提取双臂可操作度特征，为扩散动作生成提供条件 [4]；M4Diffuser 则在执行端用考虑可操作度的二次规划控制器跟踪末端目标 [5]。本文保留策略的原生动作表示，把构型选择的依据放在训练监督中；既不改变控制接口，也不把后续专家动作作为推理输入。

**任务优先级与方向速度能力。** 经典冗余控制把次任务速度限制在主任务的零空间内 [6]，并可在关节硬边界下分配剩余自由度 [7]。方向速度能力考察关节速度可行集沿指定任务方向的边界，而非所有运动方向的平均能力 [8]。本文的区别在于，几何约束作用于由动作块解码的双手位置序列，而非单帧控制器。对于共享参数的网络，输出空间的一阶性质不能直接推广到参数优化。

**多目标学习。** PCGrad 根据两个损失梯度之间的夹角修正相互冲突的更新 [9]。标量 FK 损失不变与全部双手目标不变并非同一条件：当双手已经对准目标时，平方误差的梯度可以为零，手的位置仍然可能被次任务移动。因而，与通用梯度处理的区别不在于“是否投影”，而在于保护一个标量损失的当前方向，还是保护动作块所对应的物理位置。

## III. 方法

### A. 从动作块到双手轨迹

本文考虑采用流匹配动作头的 GR00T N1.7 策略 [10]：给定图像、语言指令及当前本体状态，预测一段全身动作。记缩放后的有效动作坐标为 $z$，归一化动作序列为 $a(z)$，预测全身构型为 $\widehat q_{1:H}=D(q_0,a(z))$。$D$ 表示部署所用的动作语义：相对关节目标锚定在当前观测状态；底盘的本体坐标速度在 $SE(2)$ 上逐步积分；两夹爪沿用原控制接口。23 维动作中，夹爪的两个分量不参与冗余优化。所有手部位置均在同一世界坐标系下计算。

记 $p(q)=[p_L(q)^\top,p_R(q)^\top]^\top\in\mathbb{R}^6$。对每个有效前缀，保护的位置序列为

$$
P(z)=\operatorname{col}_{k}\,p\!\left(D(q_0,a(z))_k\right),\qquad
B=\left.\frac{\partial P}{\partial z}\right|_{z_0}.
\tag{1}
$$

$B$ 是**动作序列到位置序列**的雅可比，而非几个独立的单帧雅可比：第一帧的底盘转动即可改变之后每一帧双手在世界系中的位置。$z$ 的尺度由训练数据固定，使米、弧度与各动作范围的差异不会隐式决定投影方向。仅独立驱动且有效的通道参与求导。

### B. 名义精度和后续方向速度

设 $A^*$ 为归一化的示教动作块，$\epsilon$ 为噪声，$\tau$ 为插值系数。策略的原生流匹配损失与位置监督为

$$
\begin{aligned}
A_\tau&=(1-\tau)\epsilon+\tau A^*, &\widehat A&=A_\tau+(1-\tau)w_\theta,\\
L_{\mathrm{FM}}&=\mathbb E\,\|w_\theta-(A^*-\epsilon)\|^2,\qquad&
L_{\mathrm{FK}}&=
\frac{\sum_{n,k}m_{nk}\tau_n^2\|p(\widehat q_{nk})-p^*_{nk}\|^2}
{2\ell_p^2\max(1,\sum_{n,k}m_{nk})}.
\end{aligned}
\tag{2}
$$

其中 $\widehat q$ 从 $\widehat A$ 按式 (1) 解码，$p^*$ 使用相同的示教动作语义；$m$ 为有效帧掩码，$\ell_p=1\,\mathrm m$。$L_{\mathrm{FK}}$ 在逐帧平均时对两只手等权，不含手腕姿态与夹爪开度。这些量仍由原动作监督学习，不被位置约束保护。

令 $u$ 为独立驱动速度，$S(q)$ 为其到广义速度的映射；$\dot p=J(q)u$，其中 $J=(\partial p/\partial q)S$。对与关节坐标直接对应的驱动，其正、反可用速度 $b_i^\pm$ 取额定速度与保持时间 $T$ 内可用行程所允许速度的较小值；例如 $b_i^+=\min(u_{i,\max}^+,(q_{i,\max}-q_i)/T)$，$b_i^-=\min(u_{i,\max}^-,(q_i-q_{i,\min})/T)$。底盘按自身驱动边界处理。对给定示教双手速度 $v^*$，定义

$$
\rho(q,v^*)=\min_{\rho,u}\{\rho:\ Ju=v^*,\
-\rho b^-\le u\le\rho b^+,\ \rho\ge0\}.
\tag{3}
$$

当问题可行且需求非零时，$\rho$ 等于需求速度与同方向最大可达速度之比；$\rho<1$ 表示在速度边界内仍有余量，$\rho>1$ 则必须放宽边界才能达到需求。式 (3) 评价的是一个构型能做什么，不是回放中电机实际用了多少速度。零边界是物理约束，不能用正数替换以制造裕度；已经越限、方向不可达及使用等式松弛的解应分别记录。$u$ 可正可负；当 $v^*=0$ 时最优值为零，但此时没有指定运动方向。

在连续有效的窗口集合 $\mathcal D$ 上，前瞻项取

$$
L_{\mathrm{vel}}=
\frac{1}{\max(1,|\mathcal D|)}
\sum_{n\in\mathcal D}\frac{\tau_n^2}{HK}
\sum_{k=1}^H\sum_{j=0}^{K-1}\rho(\widehat q_{nk},v^*_{n,k+j}).
\tag{4}
$$

既有裕度基线取 $H=K=8$，式 (4) 描述完整时刻组合上的目标。基线训练和表 II 的诊断均对每窗抽取一对时刻，而非遍历 64 对组合；表 II 跨窗固定相对索引，同一窗口的梯度和差分核验也使用该索引。因此，窗口诊断不代表所有时刻组合的冲突频率。专家速度在训练时固定；若改用策略自己的预测速度，只要把动作变慢就可能降低损失。部署时既不读取未来示教，也不需要阶段标签。

### C. 动作空间的任务优先级

记基准损失 $L_0=L_{\mathrm{FM}}+\lambda_f L_{\mathrm{FK}}$，并在当前可微窗口计算 $g_v=\nabla_z(\lambda_v L_{\mathrm{vel}})$。直接优化 $L_0+\lambda_v L_{\mathrm{vel}}$ 时，速度项可以改变当前双手位置。作为替代，固定本次线性化的 $B$，在同一尺度化坐标内取

$$
\Pi=I-B^\dagger B,\qquad d=-\Pi g_v.
\tag{5}
$$

由于 $\Pi$ 为正交投影，有 $Bd=0$，且 $g_v^\top d=-\|\Pi g_v\|^2\le0$。若 $P$ 在邻域内二阶连续可微，则 $P(z+\eta d)-P(z)=O(\eta^2\|d\|^2)$。因此，只有在剩余自由度中还有速度改善方向时，次任务才产生非零更新。保护的是**当前预测位置**而非专家位置；如果手预测在把手之外，投影不会修正这个误差，修正仍来自 $L_0$。数值上，截断奇异值或使用阻尼会造成一阶泄漏，应结合秩、截断阈值及 $\|Bd\|$ 判断保护是否成立。

### D. 关节边界与有限步更新

靠近关节限位时，单纯投影得到的方向仍可能非法。在合法的线性化起点，令 $C d\le h$ 表示动作、关节位置及速度边界的线性化约束，$\Delta$ 限制局部步幅。改用

$$
d^*=\arg\min_d\tfrac12\|d+g_v\|^2
\quad\mathrm{s.t.}\quad Bd=0,\quad Cd\le h,\quad\|d\|_\infty\le\Delta .
\tag{6}
$$

零方向可行，因此 $g_v^\top d^*\le-\|d^*\|^2/2$。该不等式不保证有限步后可行：需要用原解码器重算双手偏移、关节范围和式 (3) 的实际变化，必要时回溯或不更新。不可微的活跃集切换点不在上述光滑推导内；其有限差分和左右斜率需单独检查。这一步不提供避碰、姿态保持或接触力保证。

### E. 从动作更新到网络更新

以 $s=\Pi g_v$ 或 $s=-d^*$ 代替次任务在动作输出上的梯度。在保留原网络与 $L_0$ 的情况下，加入线性代理项 $\langle z,\operatorname{sg}(s)\rangle$；$\operatorname{sg}$ 表示不对当前方向再求导，于是

$$
\nabla_\theta L_{\mathrm{update}}
=\nabla_\theta L_0+
\left(\frac{\partial z}{\partial\theta}\right)^\top s.
\tag{7}
$$

式 (7) 定义的是回传向量，代理项的数值不是物理速度损失。即使只用一条样本和最普通的梯度下降，记 $G=\partial z/\partial\theta$，次任务引起的输出变化也近似为 $-\eta GG^\top s$，而非 $-\eta s$；一般没有 $BGG^\top s=0$。批内其他样本及优化器预条件会进一步改变方向。因此，输出投影的代数性质必须与一次实际参数更新后的重新前向测量区分。默认部署方式仍为原策略生成并执行动作块，不引入额外的在线求解器。

## IV. 基线对照与结果

### A. 固定起点下的单阶段表现

在基于 BEHAVIOR-1K [11] 的 B1K-2026 移动操作仿真中，我们分析了爆米花制作任务的开门与抓袋阶段。比较对象是两个未使用任务优先级的策略：位置 FK 基线，以及在流匹配和位置 FK 之外直接叠加速度裕度的基线。两者均取第 20,000 训练步的权重；每一阶段固定一个物理起点，两个策略使用相同的随机种子、成功判据及 2,000 控制步预算。表 I 给出成功回合数与有效回合数。这里的重复试验改变的是随机种子，而不是机器人的初始构型。

**表 I　单阶段闭环诊断。差值为加权裕度相对位置 FK 的成功率之差。**

| 阶段 | 位置 FK | FK + 加权裕度 | 差值（百分点） |
|---|---:|---:|---:|
| 开门，第一组 10 个种子 | 5/10 | 1/10 | −40 |
| 开门，第二组 10 个种子 | 4/10 | 0/10 | −40 |
| 抓袋，10 个种子 | 10/10 | 5/10 | −50 |

在该起点下，加入普通裕度的既有策略在两组开门试验和一组抓袋试验中的成功次数均较少。每组配对的双侧精确 McNemar 检验分别为 $p=0.219,\ 0.125,\ 0.0625$；合并开门种子属于同一起点的探索性分析，不增加独立场景数。历史模型的训练配方尚未完整匹配，因此这些差异不能单独归因于某一项损失。完整任务的历史记录采用不同种子或步数预算，不并入表 I；无有效初始化的回合也不计为策略失败。

### B. 两种监督是否给出相反方向？

在加权裕度基线上，从 20 条验证示教中选取 24 个窗口，固定每窗的插值时间和噪声，在同一前向计算中求两个加权损失对原生流速度输出 $w_\theta$、动作解码末层权重及偏置的梯度。表 II 报告在这三个变量处的夹角余弦和范数比。它们不是在式 (5) 的尺度化坐标 $z$ 中测得的投影梯度。这里的统计单位是窗口，而非 24 个独立场景。

**表 II　位置监督与速度监督的梯度方向。范数比为同一求导变量上的加权速度损失梯度范数与加权位置损失梯度范数之比。**

| 求导变量 | 负余弦窗口 | 余弦中位数 | 范数比中位数 | 范数比最大值 |
|---|---:|---:|---:|---:|
| 动作输出 | 13/24 | −0.022 | 0.693 | 5.96 |
| 解码末层权重 | 13/24 | −0.095 | 0.397 | 5.17 |
| 解码末层偏置 | 13/24 | −0.093 | 0.382 | 5.59 |

负余弦表示沿一个损失的单独下降方向移动时，另一个损失局部上升。它并不表示两项总和的一次下降必然增大 FK 误差，更不表示整段训练由裕度梯度支配。动作输出上的余弦中位数接近零，且这些窗口没有可靠的操作阶段标注；不能据此把闭环抓空或开门失败归因于某几个梯度窗口。

### C. 限位与额定速度饱和的区别

我们另从 20 对开门、10 对抓袋回合中核对实际运动速度。对加权裕度策略的失败末段，先在每条轨迹最后 180 个控制步内计算关节速度利用率的第 95 百分位数，再取各条轨迹的中位数。在纳入该项诊断的 9 条开门、5 条抓袋轨迹中，以“额定速度与剩余行程允许速度的较小者”为分母时，两项分别为 14.67 和 267.09；仅以额定速度为分母时，分别为 0.0524 和 0.00914。后一种口径下，两类轨迹的典型高分位数都远低于额定速度。前一口径的大数值反映分母在贴近限位时可能趋零，不能作为电机速度饱和的证据，也不能证明贴限位导致了失败。基于实际执行的这两种利用率均不等同于式 (3) 的方向速度需求。

## V. 讨论

### A. 区分几何投影与减小更新幅度

一个更小的次任务步长也可能减轻对双手位置的影响。能够区分两种解释的对照是：在同一动作块上比较普通加权、降低裕度权重、通用冲突梯度投影和运动学投影，同时报告原始步幅和等范数步幅的结果。对每个合法动作块，应成对报告实际双手偏移（米）与重算的方向速度需求变化；零更新不能算作构型改善。随后在相同网络副本上固定输入、噪声和优化器状态，分别执行基准步及带次任务的一步更新，检查同一前向条件下的末端误差。两项比较回答不同问题，前者无法替代后者。

### B. 名义精度与闭环效应

对新策略的公平检验需要匹配初始化、训练示教及划分、更新步数、动作归一化和控制协议，只改变次任务的更新规则。本研究采用的仿真设置包含 200 条示教，其中 180 条用于训练、20 条用于开发诊断；已用于选取阈值或比较目标的窗口不能再作为独立测试。独立场景中的正式闭环比较应匹配起点、种子与每回合预算，并分别报告单阶段成功率、给定前一阶段完成时的下一阶段成功率，以及完整任务成功率。关节姿态、夹爪时序与接触状态不由双手位置唯一决定，因而末端误差减少不能替代这三类成功率。目前没有所提投影策略的闭环结果。

### C. 受扰恢复与外部有效性

方向速度裕度只描述瞬时运动能力，不能据此推出受扰后的恢复能力。检验恢复需要让不同构型跟踪同一双手参考，在相同控制器和扰动下比较恢复时间、终端误差与限位事件，并保留无扰对照。固定起点的仿真试验也不能回答能否迁移到其他物体或真机；后者需要独立任务、多个物理起点，以及针对真实驱动与传感器的验证。

## VI. 结论

对于具有冗余自由度的移动双臂机器人，“双手现在是否对准”和“接下来能否沿目标方向移动”是两个不同的问题。将主任务定义为解码后的双手位置序列，使次任务能够使用整段动作中的冗余，而不是用移动当前手部目标来换取速度余量。它给出的是局部输出空间的性质；从这一性质到更好的学习策略，仍须跨过共享参数更新和独立闭环执行这两道检验。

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
