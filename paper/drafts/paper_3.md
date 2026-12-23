# 面向连续移动双臂操作的前瞻任务优先级全身动作生成
# Look-Ahead Task-Priority Whole-Body Action Generation for Sequential Mobile Bimanual Manipulation

## 摘要

移动双臂机器人利用底盘、躯干和双臂的冗余自由度完成连续操作。直接生成全身动作的视觉语言动作（VLA）模型，需要同时学习当前双手的操作运动及适于后续运动的全身构型。在同一动作空间优化两类运动，对有限示教下的任务精度与构型协调提出了挑战。本文提出一种前瞻任务优先级全身动作生成方法，分别建模双手任务动作和全身构型参考，从成功示教中学习下一操作阶段的运动需求，并将其作为构型参考生成的条件。基于共享移动底盘的全身雅可比，采用解析动作融合实现任务空间运动与冗余运动的协调。在名义示教控制完全重构的条件下，该表示与原有动作控制接口一致，无需迭代逆运动学。拟通过移动双臂连续操作中的对照实验，考察任务优先分解及前瞻条件能否在保持当前操作准确性的同时，改善实际阶段衔接与有序任务进度。

**关键词**　移动双臂；视觉语言动作模型；任务优先级；全身运动学；流匹配；连续操作

## Abstract

Mobile bimanual robots exploit redundancy across the base, torso, and arms to perform sequential manipulation. Direct whole-body action generation requires a vision-language-action policy to simultaneously learn accurate task motion and configuration coordination from limited demonstrations. We propose a look-ahead task-priority whole-body action generation method that models bimanual task motion and a whole-body configuration reference separately. Predicted motion demands of the upcoming manipulation stage condition the configuration-reference generator. An analytic decoder based on the shared-base whole-body Jacobian combines the two outputs in the native control space, allowing the demonstrated nominal controls to be reconstructed without iterative inverse kinematics. Controlled experiments are designed to evaluate whether the task-priority representation and look-ahead conditioning preserve manipulation accuracy and improve ordered task progress.

**Index Terms**—Mobile bimanual manipulation, vision-language-action models, task priority, whole-body kinematics, flow matching.

## I. 引言

移动双臂机器人能够在多个工位之间移动，并完成开门、取物、搬运和装配等连续操作。视觉语言动作（Vision-Language-Action, VLA）模型通过学习观测、任务指令与控制动作之间的关系，为机器人在复杂环境中完成这些任务提供了新的途径 [1]。与固定基座机械臂相比，移动双臂机器人的底盘、躯干和双臂共同参与末端定位，扩大了操作空间，也使动作生成从预测末端运动进一步转向全身协调。

以开门取物为例，机器人既可以在较远处伸臂握住门把手，也可以移动至门旁并屈肘握住同一把手。两种构型可能满足相同的抓持要求，却对随后拉门、取物的运动产生不同影响。机器人当前采用的构型不仅关系到当前操作能否准确完成，还会影响下一阶段的运动空间和身体与环境的相对关系。近期对 BEHAVIOR-1K 的研究发现，从独立技能的适宜起点获得的较高操作成功率，并不必然转化为连续任务的可靠执行 [2]。这类阶段衔接问题涉及机器人构型、物体状态、视角及执行等因素，说明当前操作完成和后续操作可执行是需要共同考虑的问题。

传统任务优先级控制通过主任务雅可比与零空间分解，协调末端运动和冗余构型运动 [3]。冗余感知动作空间在学习策略中显式保留末端位姿未能确定的关节自由度 [4]，而 ManiDP 从示教学习任务相关的双臂可操作度，并用于指导动作生成 [5]。近年来，Robust Hybrid Diffusion（RhD）已通过分别学习笛卡尔动作与关节动作，再利用零空间融合，结合任务空间精度和关节构型多样性 [6]。这些研究为将机器人运动学结构引入动作生成提供了方法基础。

然而，面向连续移动双臂操作，仍需要研究当前任务运动与后续阶段所需的构型运动如何在学习过程中协调。底盘和躯干同时作用于双手，按身体部位划分动作，并不能直接建立双手操作相对于构型运动的优先关系。在本项目的前期专项对照中，同一近期评估协议下，位置FK基线的抓袋和开门分别成功9/10和7/10，加入速度裕度后的模型分别为6/10和1/10。这一现象提示，仅在原有动作学习目标上叠加运动能力代价，可能与当前操作精度形成冲突。如何在保持当前操作能力的基础上，利用后续任务的运动需求协调冗余自由度，是本文关注的科学问题。

为此，本文提出前瞻任务优先级全身动作生成方法。首先，将示教中的全身动作表示为当前双手任务运动和全身构型参考，并分别学习其生成分布。其次，预测下一操作阶段的运动需求，使构型参考的生成能够考虑后续操作。最后，利用共享底盘和躯干的双臂运动学关系，在解析动作融合中建立任务优先级，而不再引入独立的速度裕度优化目标。

本文的研究内容包括：

1. 建立与原生移动双臂控制接口一致的任务运动和构型参考表示，以及能够重构示教名义动作的解析融合方法。
2. 构建前瞻任务优先级双流生成过程，将下一阶段运动需求作为构型参考的条件，并在局部运动学意义下将其作用限制于冗余分量。
3. 在相同示教及连续操作协议下，分别评价当前操作精度、非目标碰扰和完整任务有序阶段进度，检验动作分解及前瞻条件的增量作用。

## II. 相关工作

### A. 冗余机器人控制与动作表示

任务优先级控制将次级运动分配到主任务雅可比的零空间，从而协调冗余机器人中的多个运动目标 [3]。全身移动操作将底盘和机械臂纳入联合运动生成 [7]。在模仿学习中，Implicit Kinematic Policies（IKP）对候选动作同时采用关节和笛卡尔表示，利用已知运动学帮助策略学习操作 [8]。ERJoint 通过指定末端位姿及冗余关节实现构型控制，其余关节由逆运动学求解 [4]。本文借鉴任务与冗余自由度的区分，针对移动双臂机器人的共享运动链，在原生全身动作流上建立局部任务空间与冗余运动的解析融合。

### B. 结构化生成式动作学习

扩散及流匹配模型能够学习多模态动作分布，对复杂操作中的动作序列建模具有优势 [1,9]。Hierarchical Diffusion Policy（HDP）预测任务空间目标，并通过运动学相关的轨迹生成组织末端和关节动作 [10]；RhD 采用独立的任务空间和关节空间扩散模型，以动态运动基元和零空间控制融合两类动作 [6]。HAF-VLA 在预训练全身动作生成器中按移动、躯干与操作等身体部位组织分层生成 [11]。与按身体部位分组不同，本文采用双手任务运动所定义的功能分解，使底盘、躯干和手臂均能在任务分量或冗余分量中参与协调，并保持原生的全身控制接口。

### C. 后续运动与连续操作

ManiDP 通过学习任务相关的可操作度特征引导双臂动作采样 [5]。DreamTrajectory 联合生成末端意图与全身动作，并依据预测执行轨迹选择动作候选 [12]。WHOLE-MoMa 使用随机化的全身控制器产生交互数据，以离线强化学习改善多阶段移动操作 [13]。这些研究表明，任务需求、构型及实际后续执行之间的联系是移动操作中的重要因素。本文利用已有成功示教的阶段信息学习后续手部运动需求，并将其作为构型参考生成的条件。前瞻信息不直接改变当前任务流的目标，其实际价值由阶段衔接实验评价。

## III. 动作表示与前瞻需求

### A. 原生控制动作

给定动作块起始观测 $o=(I,l,q_0)$，其中 $I$ 为视觉观测、$l$ 为任务描述、$q_0$ 为本体状态，策略输出有效长度 $H=16$ 的动作块。R1Pro 原生控制包含3维平面底盘本体系速度、4维躯干及左右臂各7维关节目标和2维夹爪命令，共23维。其中前21维为全身运动，夹爪命令单独处理。每个控制周期为 $\Delta t=1/30\,\mathrm{s}$，每次预测后执行前8步并重新观测。

记 $T_{B,i}$ 为第 $i$ 步底盘在动作块起始坐标系 $B_0$ 中的名义位姿，$Q_i$ 为18个躯干及臂关节的名义目标，$\xi_i$ 为反归一化后的3维底盘本体系速度。原接口中的相对关节目标 $\Delta Q_i$ 始终以动作块起始关节状态 $Q_0$ 为锚，而不是相对于上一步的增量。名义运动学递推为

$$
T_{B,i}=T_{B,i-1}\exp(\Delta t\,\widehat\xi_i),\qquad Q_i=Q_0+\Delta Q_i.
\tag{1}
$$

为统一底盘和各关节运动的描述，定义第 $i$ 步名义物理速度 $u_i=[\xi_i^\top,(Q_i-Q_{i-1})^\top/\Delta t]^\top\in\mathbb R^{21}$，并记 $x_i=(T_{B,i},Q_i)$。该转换保留底盘局部速度和关节锚点目标的原控制语义。

### B. 双腕任务空间表示

左、右手位姿由 $T_{h,i}=T_{B,i}F_h(Q_i)$ 给出，$h\in\{L,R\}$，$F_h$ 为对应运动链的正运动学。构造双腕全身几何雅可比 $J(x)\in\mathbb R^{12\times21}$，将底盘本体系速度及各关节速度映射为固定 $B_0$ 坐标系中的双腕线速度和角速度。底盘与躯干列同时作用于左右腕，对同一共享自由度只计算一列。

为建立统一运动学度量，令固定正定对角矩阵 $S$ 将无量纲速度 $v_i$ 映射为物理速度 $u_i=S v_i$，令 $C$ 对任务空间线速度与角速度作固定尺度归一化。定义

$$
B_i=CJ(x_{i-1})S,\qquad y_i=B_i v_i.
\tag{2}
$$

给定示教动作 $A^*$，按式(1)还原同一名义运动链，由 $y_i^*=B_i^*v_i^*$ 得到12维任务动作监督；夹爪监督 $c_i^*\in\mathbb R^2$ 由原示教命令提供。构型参考仍以原生全身动作中的21维运动命令作为监督。两种表示均由原始示教构造，不需要额外末端标注。

### C. 下一阶段运动需求

构型参考生成的前瞻条件取自既有示教的阶段标注。设 $k$ 为当前示教窗口之后下一阶段的起始控制帧，在该阶段起始截取长度 $K=8$ 的双腕运动短序列。以当前动作块的 $B_0$ 为参考，将示教名义运动经相同全身雅可比映射为

$$
d_j^*=CJ(x_{k+j-1}^*)u_{k+j}^*,\qquad D^*=(d_0^*,\ldots,d_{K-1}^*).
\tag{3}
$$

此处 $D^*$ 描述下一阶段初始短窗的双手运动需要，而不是机器人必须采用的构型。窗口仅在下一阶段于预定前瞻范围内开始时有效，且不跨越该阶段边界；数据缺失或超出范围的帧通过掩码 $m_{D,j}^*=0$ 标记。最大前瞻距离在训练前依据独立保留示教的有效窗口覆盖固定，不通过闭环测试结果选择。

需求预测头 $g_\eta(o)=(\widehat D,\widehat m_D)$ 根据当前观测预测双腕需求序列及各帧有效性。采用有效窗口的需求回归和有效性分类共同训练。模型的未来条件为 $\widehat Z=(\widehat m_D\odot\widehat D,\widehat m_D)$，训练和部署时均由当前观测生成；$D^*$ 及其掩码仅用于监督预测头。

## IV. 前瞻任务优先级动作生成

### A. 条件双流建模

利用预训练 VLA 的冻结视觉语言及本体观测特征，构建具有独立可训练参数的任务流与构型参考流。任务流学习当前动作块 $Y^*=\{(y_i^*,c_i^*)\}_{i=1}^{H}$，即双腕任务运动及夹爪命令。构型参考流由原生动作专家初始化，学习全身参考动作 $R^*$ 的21个运动分量。其条件概率分解为

$$
p(Y,R\mid o)=p_T(Y\mid o)\,p_R(R\mid o,Y,\widehat Z).
\tag{4}
$$

任务流不依赖未来需求或构型参考。训练构型参考流时，使用同一示教中的当前任务动作 $Y^*$ 作为配对条件；部署时以任务流生成的 $\widehat Y$ 替代。前瞻需求条件在训练和部署中均由当下观测预测。当前任务条件与未来条件在进入构型流前停止梯度，从而使构型流的训练目标不反向改变主任务流。

两流均采用条件流匹配。对目标动作 $X^*$、高斯噪声 $\epsilon_X$ 和生成时间 $\tau\in[0,1]$，定义中间态 $X_\tau=(1-\tau)\epsilon_X+\tau X^*$，并训练模型预测流速度 $w_X$，使其接近 $X^*-\epsilon_X$。两个动作表示均在真实有效动作帧内监督。

### B. 解析任务优先级融合

记 $G_i=B_i^\dagger$ 为式(2)所定义矩阵的 Moore–Penrose 广义逆，$P_i=I-G_i B_i$。原生构型参考动作经反归一化及物理解码，得到当前名义状态下的参考速度 $v_i^{\mathrm{ref}}$。融合速度定义为

$$
v_i=G_i y_i+P_i v_i^{\mathrm{ref}}.
\tag{5}
$$

第一项由任务流指定的双腕微分运动决定，第二项保留构型参考中不直接改变当前双腕微分运动的冗余部分。由回归原生控制命令获得的21维参考表示覆盖全部全身运动自由度，不需要显式选择冗余关节或学习随构型变化的零空间基。夹爪命令直接取自任务流。

**命题1（局部任务优先及名义动作重构）。** 对固定构型处的满行秩 $B_i$，有 $B_iG_i=I$ 与 $B_iP_i=0$，因此 $B_i v_i=y_i$。若两个生成器分别输出同一示教的任务标签 $y_i^*=B_i^*v_i^*$ 及参考速度 $v_i^{\mathrm{ref}}=v_i^*$，则

$$
v_i=G_iB_i^*v_i^*+(I-G_iB_i^*)v_i^*=v_i^*.
\tag{6}
$$

在初始名义状态相同且未触发边界干预时，依次应用上述恒等式，可逐步重构原示教名义动作序列。任务流与构型参考流因此具有一致的物理基础。

融合后，以 $u_i=S v_i$ 积分下一步底盘位姿及关节目标，再重新计算雅可比。输出转换为原生本体系底盘速度、相对动作块起始观测的关节目标及夹爪命令。每步只进行解析矩阵运算及运动学递推，无需迭代逆运动学。对于近奇异状态，采用固定阈值的截断奇异值分解，此时任务优先关系对应保留的可达任务子空间。若待执行前缀无法满足预定的局部运动学残差、关节及速度边界，则回退至冻结的原T001策略生成的动作块，并由原控制接口执行。回退调用的计算开销与次数纳入效率报告。

### C. 训练目标

记 $L_{\rm FM,T}$ 和 $L_{\rm FM,R}$ 为各动作流在其有效动作帧及维度上的流匹配损失。由流速度估计获得任务流和构型参考流的清动作估计 $\widehat Y$ 及 $\widehat R$；通过式(5)融合二者时，停止对参考估计 $\widehat R$ 的梯度。沿用位置FK基线的执行前缀监督，得到

$$
L_{\rm FK}=\frac{\sum_{n,i}m_{ni}\tau_n^2\Vert p(\widehat x_{ni})-p(x^*_{ni})\Vert^2}{2\ell_p^2\max(1,\sum_{n,i}m_{ni})},\qquad \ell_p=1\,\mathrm m.
\tag{7}
$$

其中 $p$ 为双手三维位置的拼接，$m_{ni}$ 为有效执行前缀和运动学数值稳定性掩码。FK监督使用前8步及原位置基线的权重标定协议；不能稳定完成可微解析解码的训练窗口保留基础流匹配监督。任务流和构型流的训练目标为

$$
L_T=L_{\rm FM,T}+\lambda_f L_{\rm FK},\qquad L_R=L_{\rm FM,R},
$$

$$
L_D=\frac{\sum_{n,j}m_{D,nj}^*\Vert\widehat d_{nj}-d_{nj}^*\Vert^2}{\max(1,\sum_{n,j}m_{D,nj}^*)}+\operatorname{BCE}(\widehat m_D,m_D^*).
\tag{8}
$$

任务流学习当前操作动作及有限步位置一致性；构型流学习与配对当前任务及预测未来需求相关联的示教全身动作；需求头独立拟合未来运动监督。本文不加入额外的速度裕度最大化损失。任务优先级通过解析动作融合建立，前瞻条件负责引导冗余构型参考的生成。

部署时按式(4)依次生成任务动作和构型参考，使用式(5)解码并执行前8步，得到新观测后重复生成。未来需求预测只参与构型参考流。训练时的当前任务标签与部署时的预测任务动作存在条件分布差异，其对实际执行的影响由闭环对照实验评价。

## V. 实验设计

### A. 任务和数据

以 BEHAVIOR-1K [14] 中的移动双臂爆米花任务（Task40）作为首要实验环境。该任务包含移动接近、开门、抓袋、持袋转移、放入、关门及启动设备等连续阶段，需要同时满足当前操作精度和全身协调要求。采用现有200条成功示教，其中180条用于训练、20条独立保留。根据八阶段标签构造前瞻需求监督，不新增人工标注、失败轨迹采集或反事实偏好数据。训练前使用已有示教核对任务需求窗口的覆盖及原生动作重构语义。

### B. 对照方法及训练

各模型以相同官方 GR00T N1.7 初始模型 [15]、训练数据划分及原有有效动作执行配置为基础，采用既有20,000步配方、batch size 64（micro-batch 32、梯度累积2），固定20K检查点为主比较点。对比三组策略：

| 模型 | 动作生成 | 未来需求 |
|---|---|---|
| Baseline（V0.2 Train001） | 原生全身流匹配与位置FK监督 | 无 |
| Task-priority | 双流分解及解析任务优先融合 | 无 |
| Look-ahead task-priority | 双流分解及解析任务优先融合 | 预测的下一阶段运动需求 |

第一组与第二组用于评价任务优先级结构的作用；第二、三组保持相同动作流结构、条件接口、解码器及采样步数，其中第二组屏蔽未来条件及其有效性标记，用于单独检验前瞻信息的贡献。报告各模型可训练参数、训练计算量、每动作块生成耗时、去噪次数以及回退比例。不将相同训练步数等同为相同计算量。若主结果支持假设，再增加计算或参数容量匹配的非分解基线，以及未来条件打乱对照，区分结构效应、前瞻信息和额外容量的贡献。

### C. 评估协议及指标

**当前操作准确性。** 在已登记的开门和抓袋专项中采用相同认证起点、种子和正式专项控制协议，每项进行10次试验，预算为每回合2000步，按照实际开门或抓持完成条件统计成功次数和有效回合数。

**非目标碰扰。** 根据现有评估中的实际非目标接触及物体状态改变证据统计不期望的扰动事件。未记录或证据不足的状态标为未知，不得计作无碰扰。

**完整任务有序进度。** 依据已有完整任务协议，在场景301–310及配对种子下比较各模型，沿用正式4857步预算、TE开启、RTC关闭。优先采用同起点10回合初筛；如得到真实改善，再扩展至已有三轮配对种子协议（760301–760310、761301–761310、762301–762310），每模型30回合。完整任务的主指标是实际连续完成的阶段数和各阶段到达次数，提前操作后续部件不计为跳过前置阶段的有效进展。若既有基线配置无法逐项对应，则补齐缺失的同条件对照，而非混合不同评估批次。正式统计按独立场景汇总配对差异及不确定性，区分相同场景的重复种子与独立起点。

### D. 已有依据与实验假设

现有同口径近期专项评估显示，T001、T002和T005的抓袋完成次数分别为9/10、6/10和3/10，开门分别为7/10、1/10和0/10。同期的完整任务评估中，历史累计进度分别为31.25%、35.00%和38.75%，但实际有序阶段均值为1.4、1.4和1.5，提前启动分别出现1、3和4次。上述结果说明累计进度的变化不能代替实际有序阶段推进，以及为何必须同时检验当前操作准确性。这些结果是既有方案的实验依据，本文提出的方法尚未进行正式训练或评估。

首轮实验依次检验任务优先分解是否保持当前操作精度、前瞻需求条件是否改善有序阶段推进，以及该改善是否伴随新的非目标碰扰。若观察到真实改善，再在独立初态和其他已完成实验准备的连续操作任务上复验。若专项明显下降、碰扰增加或任务推进未改善，则结果不支持所研究假设。位置误差、未来需求预测误差及回退比例仅用于解释实际结果。

## VI. 讨论与结论

本文将移动双臂动作生成中的当前操作与全身构型协调组织为两个有明确物理含义的动作流，在共享底盘和躯干的双臂运动学关系下进行解析融合。下一操作阶段的预测运动需求参与构型生成，以研究在当前任务优先的前提下改善连续操作的可能性。

解析融合的任务优先性质建立在名义瞬时运动学上，实际接触、环境障碍、有限步运动及模型预测误差仍会影响任务执行。现有成功示教提供了学习任务需求和构型运动关联的监督，而非关于所有替代构型后续结果的比较。本文将通过当前精度、实际碰扰和有序阶段推进的对照实验检验该结构的实际收益，从而评价传统任务优先级运动学与前瞻 VLA 动作生成结合的适用性。

## 参考文献

[1] K. Black et al., [π0: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164), 2024.

[2] K. Rui et al., [Diagnosing Semantic Handoff Failures in Agent-Orchestrated Vision-Language-Action Skill Composition](https://arxiv.org/abs/2607.06256), preprint, 2026.

[3] Y. Nakamura, H. Hanafusa, and T. Yoshikawa, [Task-Priority Based Redundancy Control of Robot Manipulators](https://doi.org/10.1177/027836498700600201), IJRR, 1987.

[4] P. Mazzaglia et al., [Redundancy-aware Action Spaces for Robot Learning](https://doi.org/10.1109/LRA.2024.3416074), IEEE RA-L, 2024.

[5] Z. Li et al., [ManiDP: Manipulability-Aware Diffusion Policy for Posture-Dependent Bimanual Manipulation](https://arxiv.org/abs/2510.23016), 2025.

[6] S. Wu et al., [Robust Hybrid Diffusion: Unifying Task Space and Joint Space for Robot Manipulation](https://doi.org/10.1109/LRA.2026.3745015), IEEE RA-L, 11(12), 13853–13860, 2026. [作者接受稿](https://eprints.whiterose.ac.uk/id/eprint/247118/1/RhD2026.pdf).

[7] J. Haviland, N. Sünderhauf, and P. Corke, [A Holistic Approach to Reactive Mobile Manipulation](https://doi.org/10.1109/LRA.2022.3146554), IEEE RA-L, 2022.

[8] A. Ganapathi et al., [Implicit Kinematic Policies: Unifying Joint and Cartesian Action Spaces in End-to-End Robot Learning](https://arxiv.org/abs/2203.01983), ICRA, 2022.

[9] C. Chi et al., [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137), RSS, 2023.

[10] X. Ma, S. Patidar, I. Haughton, and S. James, [Hierarchical Diffusion Policy for Kinematics-Aware Multi-Task Robotic Manipulation](https://arxiv.org/abs/2403.03890), CVPR, 2024.

[11] L. Gu et al., [HAF-VLA: Hierarchical Action Flow Framework for Humanoid Vision-Language-Action Control](https://arxiv.org/abs/2610.26584), preprint, 2026.

[12] Z. Yang et al., [DreamTrajectory: Trajectory-Guided Action Generation with World Model Alignment for Mobile Manipulation](https://arxiv.org/abs/2608.01381), preprint, 2026.

[13] S. Jauhri, V. Prasad, and G. Chalvatzaki, [Whole-Body Mobile Manipulation using Offline Reinforcement Learning on Sub-optimal Controllers](https://arxiv.org/abs/2604.12509), preprint, 2026.

[14] C. Li et al., [BEHAVIOR-1K: A Benchmark for Embodied AI with 1,000 Everyday Activities and Realistic Simulation](https://proceedings.mlr.press/v205/li23a.html), CoRL, PMLR 205, 2023.

[15] NVIDIA, [Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T), model and software release.
