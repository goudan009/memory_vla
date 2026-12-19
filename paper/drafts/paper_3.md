# 面向移动双臂操作的任务优先级运动学引导全身动作学习

# Task-Priority Kinematic Learning for Whole-Body Action Generation in Mobile Bimanual VLA Policies

> **Paper 3 · Paper V0.4 研究稿 · 2026-12-19**  
> 面向机器人学期刊的候选论文主线（原目标 RA-L，投稿期刊待结果确定）。本稿修订论文方案，尚未验证所提零空间学习方法的闭环收益。文中“已观察”“待验证”“拟验收”分别表示已有诊断证据、研究假设和预先规定的决策条件。Paper 版本与模型版本相互独立。
>
> 原 [Paper V0.3 可恢复性学习与闭环执行完整稿](https://github.com/goudan009/memory_vla/blob/cda3acb116345bf0b659956df7293bd094f6c00d/paper/drafts/paper_3.md) 保留原始有限时域恢复 QP 推导及实验框架。当前优先解决名义动作生成的精度—构型冲突；恢复能力作为后续独立验证，触觉和记忆留给后续论文。
>
> 实验事实及证据身份见 [Task40 运动学补证](../../Output/B1k2026/v0/v04/kinematics_evidence_2026-12-19.md)，训练和评估执行沿用 [V0.4 plan-v003](../../Output/B1k2026/v0/v04/workflow/plan-v003.json) 与工作台。后续研究的详细实施和验收见 [Paper 3 实验路线](paper_3_plan.md)。

## 摘要

移动双臂视觉语言动作（VLA）策略需要协调底盘、躯干和双臂。在有限机器人示教数据下，关节动作拟合难以显式表达不同自由度对操作末端的耦合影响。正向运动学（FK）监督能够直接约束末端位置，而给定末端任务的冗余构型还具有不同的后续运动能力。直接叠加运动学精度与速度裕度损失可能使两种优化方向相互干扰。对于 Task40 微波炉爆米花任务，既有模型的固定起点配对评估观察到引入裕度后的开门和抓袋成功率下降；真实 Train002 模型在 24 个验证窗口中有 13 个窗口出现 FK 与裕度的负梯度余弦。该证据支持局部优化目标存在干扰的假设，尚不确定其对闭环失败的因果贡献。本文拟提出面向全身动作块的任务优先级运动学引导学习方法，通过原生动作解码构造双手任务空间雅可比，在保持当前名义末端位置的一阶约束下，将后续任务方向速度裕度的更新分配至有效冗余自由度。该方法复用原始 VLA 架构及既有成功示教，训练时使用固定的专家未来运动需求，部署时不依赖未来示教和人工阶段标签。拟通过局部运动学可行性实验、真实网络梯度对照、单阶段及长程闭环评估检验方法对操作精度、构型能力和阶段衔接的独立作用。[待实测：新方法相对位置 FK 基线和普通裕度基线的定量提升、不确定性、多任务及真机结果。]

**关键词**　视觉语言动作模型；移动双臂；全身运动学；任务优先级；速度裕度；冗余构型；模仿学习

## Abstract

Whole-body vision-language-action (VLA) policies for mobile bimanual manipulation must coordinate the base, torso and arms. With limited demonstrations, joint-space imitation alone does not explicitly represent the propagation of whole-body action errors to task-space accuracy. Forward-kinematics supervision addresses positional accuracy, while redundant configurations with comparable hand positions may support different subsequent task velocities. Preliminary paired evaluations on a fixed initialization of Task40 show reduced door-opening and bag-grasping success for an existing velocity-margin variant; an offline audit with the actual Train002 model finds negative FK–margin gradient cosine in 13 of 24 validation windows. These observations motivate, but do not establish a causal benefit of, a task-priority formulation. We propose to use the Jacobian of the physically decoded action chunk to redistribute margin-improving updates within the local null space of the primary hand-position task. The proposed method uses the existing VLA architecture and successful demonstrations, with fixed future task-motion labels during training only. Planned experiments compare task-space accuracy, configuration-dependent directional capability, manipulation success and stage transitions under matched conditions. [Quantitative results of the proposed method remain to be measured.]

## I. 引言

移动双臂机器人能够通过底盘与全身关节运动完成跨工位定位、抓取、搬运和精细操作。但是在小样本示教下，学习高维动作空间存在三个相互关联的问题。

首先，动作误差与末端误差存在运动学耦合。底盘旋转造成的双手偏移与机械臂局部角度偏差的效果不同，独立监督动作维度未显式利用这一结构。其次，机器人具有冗余自由度。即使两种构型具有近似的双手末端位置，它们的关节剩余行程、沿后续任务方向可产生的最大速度仍可能不同。最后，操作需要同时满足当前接触目标与后续运动，例如抓住微波炉门把手之后继续拉门，或抓住袋子之后向另一位置搬运。提升后续构型能力时必须控制当前抓取和接触位置的误差。

前期 V0.2 在原有流匹配学习上增加位置 FK 监督；V0.4 再引入任务相关速度裕度和构型序列前瞻。现有对照发现 V0.4 Train002 的开门 1/20、抓袋 5/10，V0.2 Train001 分别为 9/20、10/10（固定起点的 20、10 对诊断回合）。真实模型的梯度分析还显示部分窗口中裕度梯度与 FK 梯度方向相反，且加权范数比可达约 6 倍。与此同时，失败末段的异常高关节利用率主要来自位置限位收紧分母接近零，不能据此推断额定速度饱和。上述结果提示需要研究精度与构型能力的协调机制，并区分预测、执行、限位及受阻等失败原因。

本研究提出一个明确问题：**给定相同视觉语言任务和初始机器人状态，能否通过运动学任务优先级引导 VLA 预测动作块，使其保持名义末端操作精度，同时具备更好的后续任务方向运动能力？**

拟验证三项贡献，最终仅保留实验证据支持的表述。

1. 利用真实网络前向、动作物理解码、逐阶段轨迹和配对闭环回合建立精度—裕度优化干扰的可复核诊断。
2. 将经典全身冗余运动学任务优先级扩展到 VLA 动作块的训练梯度，通过考虑完整解码链和物理约束的零空间更新协调目标。
3. 通过固定预算消融、同参考任务异构型及独立闭环实验，检验学习到的构型是否改善后续任务运动和阶段衔接，并量化名义精度的代价。若进一步证明受扰恢复价值，可加入共享在线纠偏器独立对照；不能由裕度指标直接宣称恢复能力。

## II. 相关工作

**全身动作学习与机器人本体先验。** 动作块模仿学习 [1] 与通用 VLA [2] 为现有模型提供基础。冗余感知动作空间 [3]、双臂可操作度引导策略 [4] 和移动操作可操作度控制 [5] 已为全身构型学习提供相关方法。本文优先复用同一物理动作空间、视觉语言主干与动作专家，以解析 FK、雅可比、驱动和关节边界作为机器人本体知识，不引入新的机器人 token、结构编码或视觉注意力模块，避免同时改变多个解释变量。BodyVLA 类显式本体表征可作为未来多本体泛化方向；若任务优先级方法无法满足精度要求，再有针对性研究网络表征因素。

**任务方向速度能力与任务优先级控制。** 由关节速度盒和雅可比定义的任务空间方向速度集合 [7] 可描述局部运动能力。冗余任务优先级 [14] 和硬关节边界下的优先任务求解 [8] 为精度保护提供经典依据。本文的待验证区别是将物理解码后的序列任务雅可比用于动作学习更新，并显式核验其与共享参数学习、归一化及闭环效果的关系。单独使用 FK、速度裕度或零空间投影的数学形式均不足以构成独立创新。

**多目标学习与执行反馈。** 通用 PCGrad [15] 通过冲突方向投影处理多任务梯度，应作为必要的强对照。可微轨迹优化 [9]、基于状态反馈的执行层纠偏 [6] 和示教噪声训练 [10] 是后续恢复研究的重要参照。本文需区分语义目标错误、接触异常和给定名义轨迹的运动学构型能力；先解决初始动作及名义执行，后续才评估状态反馈纠偏。

## III. 问题定义与原有方法

### A. 全身构型、驱动关系与动作解码

令 $q=[q_b^\top,q_s^\top,q_l^\top,q_r^\top]^\top$，其中底盘、躯干、左右臂共同决定双手位置 $p(q)=[p_L^\top,p_R^\top]^\top\in\mathbb R^6$。B1K-2026 现有 23 维动作含两夹爪变量；其余是 21 个运动学动作分量，独立驱动维数以实际接口校核。夹爪不进入冗余速度优化。

$$
T_{Wh}(q)=T_{WB}(q_b)T_{BS}(q_s)T_{Sh}(q_h),\quad
\dot q=S(q)u,\quad J(q)=\frac{\partial p}{\partial q}S(q).
\tag{1}
$$

$S$ 是驱动映射，$u$ 为物理控制速度。$p$ 的单位为 m。采用统一世界参考系，以同一物理起点比较双手轨迹。动作解码器 $D$ 必须复用原生语义：关节相对目标以窗口起点为锚，不能重复累加；底盘 body twist 通过 SE(2) 积分；夹爪动作保持原义。末端位置可写为 $P(a)=\operatorname{stack}_{k=1}^H p(D_k(a;q_0))$，$a$ 表示归一化的干净动作块。

### B. 位置 FK 对操作精度的监督

令 $A^*$ 为规范化的专家动作、$\epsilon$ 为噪声、$\tau$ 为数据插值系数。原生流匹配约定下

$$
A_\tau=(1-\tau)\epsilon+\tau A^*,\quad
\widehat A=A_\tau+(1-\tau)w_\theta,\quad
\mathcal L_{\mathrm{FM}}=\mathbb E\|w_\theta-(A^*-\epsilon)\|^2.
\tag{2}
$$

有相同解码语义的专家参考位置 $p_k^*$ 时，

$$
\mathcal L_{\mathrm{FK}}=
\frac{\sum_{n,k}m_{nk}\tau_n^2\|p(\widehat q_{nk})-p^*_{nk}\|^2/(2\ell_p^2)}
{\max(1,\sum_{n,k}m_{nk})}.
\tag{3}
$$

$m$ 为有效前缀掩码，$\ell_p=1$ m；拼接双手位置后除以 2 以平均双臂。原有姿态项曾出现退化，本轮先沿用位置 FK；姿态、夹爪和原有全身动作拟合继续由 FM 学习并作为独立评价。局部 $\delta p\simeq J_q\delta q$，因此 FK 损失具有 $J_q^\top J_q$ 所决定的误差传播结构。

### C. 任务相关速度裕度及序列前瞻

对合法构型和保持时间 $T$，关节双向速度边界为

$$
b_i^+=\min(u_{i,\max}^+,(q_{i,\max}-q_i)/T),\quad
b_i^-=\min(u_{i,\max}^-,(q_i-q_{i,\min})/T).
\tag{4}
$$

平面底盘使用核验后的独立驱动边界。关节角与线速度单位分别对应自身通道，归一化需求系数无量纲。零、负边界和已经越限的状态单独处理，不能通过任意分母截断构造优良裕度。对给定专家任务速度 $v^*$，

$$
\rho(q,v^*)=\min_{u,\rho\ge0}\rho,\quad
J(q)u=v^*,\quad -\rho b^-(q)\le u\le\rho b^+(q).
\tag{5}
$$

$M=1-\rho$。对非零 $v^*$，$\rho=\|v^*\|/v_{\max,\mathrm{dir}}$，即沿任务需求射线达到速度盒映射边界所需的比例。工程实现还可能采用已登记的微小等式松弛；精确 LP 与松弛 LP 必须单独核验。它衡量局部速度能力，与实际执行速度利用率并非同一统计量。

V0.4 Train002 使用 $H=K=8$ 的序列前瞻，对预测构型 $\widehat q_k$ 评价固定示教短时后续速度 $v_j^*$：

$$
C_n=\frac{1}{HK}\sum_{k=1}^H\sum_{j=0}^{K-1}
\rho(\widehat q_{nk},v^*_{n,k+j}),\qquad
\mathcal L_{\mathrm{vel}}=\frac{\sum_{n\in\mathcal D}\tau_n^2 C_n}
{\max(1,|\mathcal D|)}.
\tag{6}
$$

$\mathcal D$ 仅包含连续有效的完整窗口；训练用抽样估计，离线按完整网格计算。不能让模型自身预测速度替换专家固定需求，否则减速可能虚假改善目标。现有加权优化为

$$
\mathcal L_{\mathrm{sum}}=\mathcal L_{\mathrm{FM}}+
\lambda_f\mathcal L_{\mathrm{FK}}+\lambda_v\mathcal L_{\mathrm{vel}}.
\tag{7}
$$

Train003 在此基础上改变底盘速度盒的裕度评价系数，沿用原任务速度和关节边界；它是对底盘参与先验的受控实验，尚未使用本文的零空间梯度方案。公式和冻结配方见 [V0.4 说明](../../Output/B1k2026/v0/v04/version_intro.md) 及 [底盘先验](../../Output/B1k2026/v0/v04/task_base_candidate.md)。

### D. 梯度冲突与证据的含义

对同一窗口、相同输入噪声及流匹配时间，在指定变量 $z$ 上定义加权梯度 $g_f=\nabla_z(\lambda_f\mathcal L_{\mathrm{FK}})$、$g_v=\nabla_z(\lambda_v\mathcal L_{\mathrm{vel}})$。

$$
c_{fv}=\frac{g_f^\top g_v}{\|g_f\|\|g_v\|},\quad
r_{vf}=\frac{\|g_v\|}{\|g_f\|}.
\tag{8}
$$

近零梯度单独标注，不给未定义余弦赋予极端物理解释。$c_{fv}<0$ 表示一阶独立下降方向局部对抗，但总更新对 FK 的影响还取决于 FM、梯度范数、学习率、优化器及网络耦合。例如仅考虑 FK 与裕度，沿负梯度和更新时 FK 一阶变化为 $-\eta(\|g_f\|^2+g_f^\top g_v)$。只有括号为负才直接预测 FK 增加，单凭负余弦不能推出该结果。权重系数、损失值占比、梯度范数比三者必须分开报告。

## IV. 拟议方法：运动学任务优先级动作学习

### A. 保留名义操作任务，利用解码后的冗余

经典单构型关系 $N_q=I-J_q^\dagger J_q$ 可令 $J_q N_q=0$ [14]。VLA 的一个动作块同时影响多个预测时刻，尤其底盘早期指令影响后续整段轨迹，只投影单帧关节坐标会遗漏这种耦合。

令 $z$ 为经过明确尺度化的有效动作输出坐标，$a=a(z)$ 为归一化动作块，固定当前状态 $q_0$。构造保护任务映射 $P(z)$，拼接前缀全部有效预测帧的双手末端位置。冻结当前样本对应的线性化矩阵

$$
B=\left.\frac{\partial P(z)}{\partial z}\right|_{z=z_0}.
\tag{9}
$$

$B$ 由原生解码链的导数组成，包含反归一化、锚定目标、底盘积分与跨时刻耦合。默认保护双手位置，夹爪及无效掩码通道从候选变量中排除。受限驱动方向不允许独立优化。若明确需要姿态保持，将相应局部旋转残差雅可比附加到 $B$ 并报告冗余减少的代价。选择坐标尺度是方法参数，使用训练集固定且各对照一致；不能直接对 m、rad、归一化无量纲通道混用欧氏度量。

### B. 投影裕度优化方向

在已选尺度化空间内，令 $\Pi=I-B^\dagger B$（Moore–Penrose 伪逆），$g_v=\nabla_z(\lambda_v\mathcal L_{\mathrm{vel}})$。定义

$$
d_v=-\Pi g_v .
\tag{10}
$$

对精确投影，$\Pi$ 对称幂等，因此

$$
B d_v=0,\qquad
g_v^\top d_v=-\|\Pi g_v\|^2\le0 .
\tag{11}
$$

若 $P$ 在该邻域二阶连续可微，有限步变化为 $P(z+\eta d_v)=P(z)+O(\eta^2\|d_v\|^2)$。式 (11) 保证的是附加裕度方向在当前线性化下不改变被保护的末端位置，并具有裕度下降的一阶方向；如果 $\Pi g_v$ 近零，则当前保护条件下没有有效的局部改善方向。秩缺失需记录 SVD 阈值、秩、条件数及 $\|B\Pi\|$。阻尼近似只能给近似保护，必须报告泄漏。独立的关节位置和速度边界仍需满足，此投影不能保证避碰、接触、动力学安全或后续连续轨迹可行。

### C. 受限局部优化和有限步验证

若零空间方向接近限位或受到动作边界限制，则在同一坐标系求解小规模局部 QP：

$$
\begin{aligned}
d^*=\arg\min_d&\quad \tfrac12\|d+g_v\|^2\\
\mathrm{s.t.}&\quad Bd=0,\quad C(z)d\le h(z),\quad \|d\|_\infty\le\Delta .
\end{aligned}
\tag{12}
$$

$C,h$ 由已解码物理动作和关节约束线性化构造。先对合法构型实施此增量；已越限的样本单独进入可行性恢复分析。零方向在合法起点可行，故最优目标不高于零方向目标，推出 $g_v^\top d^*\le-\|d^*\|^2/2$。必须重算非线性 FK、实际关节位置/速度及精确 LP；采用有限步回溯或跳过无改善的窗口。保护阈值由开发集和操作公差确定后冻结，不能根据测试结果临时放宽。比较未投影、低权重、通用 PCGrad 与运动学投影的等范数更新；同时比较原始梯度步幅，防止只因步幅变小获得有利结果。

### D. 回传至 VLA 网络及验证边界

第一版不修改 GR00T N1.7 的结构。保留 FM+FK 反传，冻结当前局部投影方向，将裕度项输出梯度替换为 $\Pi g_v$（或受限 QP 中 $-d^*$）。在选定的尺度化坐标中可用停止梯度的线性代理项：

$$
\mathcal L_{\mathrm{proxy}}=\langle z,\operatorname{sg}(\Pi g_v)\rangle,\qquad
\nabla_\theta\mathcal L_{\mathrm{update}}
=\nabla_\theta\mathcal L_{\mathrm{base}}+
\left(\frac{\partial z}{\partial\theta}\right)^\top\Pi g_v.
\tag{13}
$$

$\mathcal L_{\mathrm{base}}=\mathcal L_{\mathrm{FM}}+\lambda_f\mathcal L_{\mathrm{FK}}$。代理项用于规定更新向量，其数值不是可解释的裕度损失；应另行记录原始真实损失。共享参数的输出变化通常包含模型 NTK、批间作用、Adam 预条件和动量等因素，所以 $B\Pi=0$ 不能自动推出参数更新后的末端误差不变。E2 必须先做动作空间局部试验，再在真实模型副本上固定输入执行一次实际优化步并重新前向，比较 $\Delta L_{\mathrm{FK}},\Delta L_{\mathrm{FM}},\Delta\rho$。如共享参数重更新破坏保护，考虑引入基于真实步后误差的信赖域/步长控制，或保留推理侧受限候选作为替代路线；无证据时不宣称严格训练保证。

训练仅利用已有示教和机器人运动学模型；默认推理仍为原始 VLA 动作块执行。若现有预测无法满足操作姿态要求或构型能力没有改善，本方法需要调整或回退，不能只凭负余弦统计决定投入新训练。

### E. 后续可选的在线纠偏

沿现有 paper V0.3 的有限时域恢复 QP，可以给固定名义任务轨迹注入同一执行扰动，并比较不同构型在同一状态反馈控制器下的残差、恢复期限和成功率。训练侧专家参考和推理侧模型名义参考明确区分，禁止推理使用后续示教真值。只有共享控制器对照证明构型学习提供额外作用，才考虑论文加入闭环执行子模块或更复杂的可恢复性监督。触觉接触估计、错误重试及记忆决策不属于本稿的必要组件。

## V. 实验

### A. 平台与固定配方

首轮使用 B1K-2026 Task40 的 200 条示教，固定 180/20 qnext 划分、官方 N1.7 初始化、Batch64（32×2）、seed42、20K 步、相同动作归一化和评估控制协议。对照中历史模型的实际配方先核验；不将所有历史权重假定为完全同预算训练。使用已登记的 V0.2 Train001、V0.4 Train002、Train003 的 20K 权重，不再为已存在的同配方对照重复训练。新训练仍需先通过离线门槛并确认资源预算。

### B. 对照矩阵

| 方法 | FM | 位置 FK | 裕度 | 梯度协调 | 身份/状态 |
|---|---|---|---|---|---|
| 原始动作学习 | ✓ | — | — | — | 同配方 Baseline，核验现有权重 |
| FK-only | ✓ | ✓ | — | — | V0.2 Train001·20K |
| 普通裕度 | ✓ | ✓ | ✓ | 加权和 | V0.4 Train002·20K |
| 底盘先验裕度 | ✓ | ✓ | ✓ | 加权和 | V0.4 Train003·20K |
| 低裕度权重 | ✓ | ✓ | ✓ | 固定低权重 | 必要时新增，先离线 |
| 通用梯度冲突干预 | ✓ | ✓ | ✓ | PCGrad | 候选，先离线 |
| 运动学任务优先级 | ✓ | ✓ | ✓ | 式 (9)–(13) | 本文候选，待验证 |

普通裕度、底盘先验与零空间投影涉及不同变量。若 Train003 按公平协议表现优于 Train002，选择 Train003 的裕度定义为后续加权、PCGrad 和运动学优先级的共同基础；反之保留更有证据支持的定义。所有候选统一标定实际梯度尺度，不能把更小的裕度权重带来的收益全部归因于投影。

### C. 实验任务和指标

- 机制实验：同一末端参考和初始物理约束的不同合法构型，比较精确方向 LP 需求、位置限位距离、额定速度利用率，使用共同任务速度和窗口。
- 真实模型梯度：逐样本报告 FM、FK、LP 及基准 FM+FK，在动作输出和动作末层的余弦、加权范数比、近零/无效窗口、精确差分和活跃集切换。必要时报告参数实际更新后的变化。
- 闭环：先 Task40，完整任务与各物理前置条件合格的独立阶段（开门、抓袋、运袋、放入、关门、按键等以实际任务定义为准）各 10 个有效回合。严格匹配起点、实例、seed、步数、控制模式、成功判据与权重。完整任务与单阶段协议分别统计；同一次正式对照预算统一 2000 步，共用配对实例/seed。
- 主要结果：成功/有效分母、末端位置误差（m 或 cm，RMSE/P95）、相同阶段事件成功率、阶段间转移率、完整任务成功率和置信区间。补充底盘位移/转动、关节限位距离及有效接近限位比例、独立额定速度利用率 P95/P99、方向速度裕度 P05/瓶颈、预测—执行偏差和视频人工核验。没有有效事件覆盖的格子记为缺项。
- 统计单位：配对回合或独立场景/示教 episode，不把连续帧或重复噪声窗口当作独立场景。报告配对差和双侧精确 McNemar，以 bootstrap 按 episode/场景聚类给出连续量不确定性。10 回合是初筛预算；正式论文如需更稳定的不确定性估计，另行预注册场景及训练种子扩展。
- 外部有效性：Task40 方法通过后迁移到已采集的 Task0/34 中具代表性的独立任务，再考虑实际移动双臂设备少量示教数据。固定任务目标、驱动模型和真实传感输入；不同平台不共享未核验 URDF 或速度边界。只有实际真机试验完成后才写真机结果。

## VI. 已有结果与讨论（探索性证据）

### A. 单阶段配对

| Task40 20K | V0.2 Train001（FK-only） | V0.4 Train002（普通裕度） | 配对差 | V0.4 Train003 |
|---|---:|---:|---:|---|
| 开门 seed 42–51 | 5/10 | 1/10 | −40 pp | 待有效结果 |
| 开门 seed 52–61 | 4/10 | 0/10 | −40 pp | 待有效结果 |
| 开门合并 | 9/20 | 1/20 | −40 pp | 待有效结果 |
| 抓袋 seed 42–51 | 10/10 | 5/10 | −50 pp | 待有效结果 |
| 完整任务 | 历史记录 0/10（超时） | 历史记录 0/10（超时） | 不构成严格配对 | 待有效结果 |
| 运袋/放入 | 起点有效性不足 | 起点有效性不足 | 不计入成功率 | 待有效结果 |

以上开门、抓袋为同物理起点、配对 seed 的诊断阶段，开门合并探索性双侧 McNemar $p=0.021484375$，抓袋 $p=0.0625$。开门各 10 回合的 $p$ 分别为 0.21875 和 0.125。合并分析复用同一物理起点，没有独立场景泛化结论。完整任务历史协议和种子不一致，尚不能证明 V0.4 完整任务或阶段衔接优于 FK-only。

### B. Train002 真实梯度

| 指标 | 动作输出 | 动作末层 W | 动作末层 b |
|---|---:|---:|---:|
| FK–LP 负余弦 | 13/24 | 13/24 | 13/24 |
| FK–LP 余弦中位数 | −0.02174 | −0.09472 | −0.09313 |
| FK–LP 最小余弦 | −0.50697 | −0.78491 | −0.85981 |
| LP/FK 加权范数比中位数 | 0.69275 | 0.39722 | 0.38175 |
| LP/FK 加权范数比最大值 | 5.96134 | 5.17376 | 5.59237 |
| LP 与 FM+FK 负余弦 | 10/24 | 13/24 | 12/24 |

24 窗来自 20 个验证 episode，真实 checkpoint 已核验，CPU 原生前向实际生成对应梯度。结果表明一部分窗口方向冲突且相对梯度幅度很大；中位数靠近零，不能解释所有训练过程或认定冲突导致闭环失败，也没有确认哪个精细操作阶段更易冲突。缺乏可信阶段标注，需进一步验证。表中是当时保存的加权梯度范数而非 Loss 百分比。

### C. 物理速度指标口径

对开门 20 对、抓袋 10 对的 60 条已评估轨迹（14324 个实测快照），失败末 180 tick 中的位置收紧速度利用率 P95 中位数分别为 14.6683（9 条开门失败）和 267.0888（5 条抓袋失败）。如果仅按额定速度分母计，分别为 0.05238、0.009138。位置收紧后分母趋零会放大利用率；剔除离限位不超过 0.001 rad 的运动通道后，位置收紧 P95 分别为 0.4239 和 0.1543。必须区分位置受限与额定速度饱和；该阈值只用于敏感性分析，并未改变真实限位。事件窗口覆盖有限，失败原因仍需依据预测—实际轨迹与事件核验。

### D. Train003 与研究决策

Train003 的 20K 训练里程碑已完成。其底盘先验只改变裕度评价，不是本文任务优先级方法。正式评估尚未形成可审计的完整闭环矩阵。原启动失败、取消、进程异常、无效初始化等不计为模型失败；后续只登记已有计划恢复后的有效回合和最终结果。训练 loss 不能替代成功率、末端误差或衔接能力。当前决策是保持已完成权重，先做 E1/E2，暂缓未经批准的下一次训练。

## VII. 结论

当前证据确认已有加权运动学学习存在局部梯度干扰，并提示阶段性能和速度指标解释需要改进。本文拟利用动作块运动学任务优先级，在解析的有效冗余子空间内优化构型。所提方案是否比等权重/低权重/PCGrad 等方法更优，仍须通过真实模型更新、可行性与闭环对照验证。最终投稿贡献应由 E0–E6 结果选择，不能将待验证假设写成结论。

## 参考文献

沿用既有研究稿相关文献，投稿前核对最终出版信息、正文引用和 BibTeX。新增 [14] 和 [15] 已核对出处。

[1] T. Z. Zhao, V. Kumar, S. Levine, and C. Finn, “Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware,” Robotics: Science and Systems, 2023. [Proceedings](https://www.roboticsproceedings.org/rss19/p016.html).

[2] NVIDIA, “Isaac GR00T N1.7: Open Reasoning VLA Model for Humanoid Robots,” 2026, 官方模型资料. [Model release](https://huggingface.co/blog/nvidia/gr00t-n1-7); [Code](https://github.com/NVIDIA/Isaac-GR00T).

[3] P. Mazzaglia, N. Backshall, X. Ma, and S. James, “Redundancy-aware Action Spaces for Robot Learning,” IEEE Robotics and Automation Letters, 2024. [DOI: 10.1109/LRA.2024.3416074](https://doi.org/10.1109/LRA.2024.3416074).

[4] Z. Li et al., “ManiDP: Manipulability-Aware Diffusion Policy for Posture-Dependent Bimanual Manipulation,” 2025. [arXiv:2510.23016](https://arxiv.org/abs/2510.23016).

[5] J. Dong et al., “M4Diffuser: Multi-View Diffusion Policy with Manipulability-Aware Control for Robust Mobile Manipulation,” 2025. [arXiv:2509.14980](https://arxiv.org/abs/2509.14980).

[6] F. Mohsen et al., “SPINDLE: Real-Time Proprioceptive Correction for Execution-Robust Action-Chunked VLAs,” preprint, 2026. [arXiv:2611.41225](https://arxiv.org/abs/2611.41225).

[7] S. Stradovnik and A. Hace, “Task-Oriented Evaluation of the Feasible Kinematic Directional Capabilities for Robot Machining,” Sensors, vol. 22, no. 11, 4267, 2022. [DOI: 10.3390/s22114267](https://doi.org/10.3390/s22114267).

[8] F. Flacco and A. De Luca, “Fast Redundancy Resolution for High-Dimensional Robots Executing Prioritized Tasks under Hard Bounds in the Joint Space,” IROS, 2013. [DOI: 10.1109/IROS.2013.6696708](https://doi.org/10.1109/IROS.2013.6696708).

[9] Z. Xu and Y. She, “LeTO: Learning Constrained Visuomotor Policy with Differentiable Trajectory Optimization,” 2024. [arXiv:2401.17500](https://arxiv.org/abs/2401.17500).

[10] M. Laskey, J. Lee, R. Fox, A. Dragan, and K. Goldberg, “DART: Noise Injection for Robust Imitation Learning,” 2017. [arXiv:1703.09327](https://arxiv.org/abs/1703.09327).

[11] “From Error Accumulation to Error Contraction: Stable Long-Horizon Embodied Manipulation via Primitive-Space Correction,” IEEE Robotics and Automation Letters, vol. 11, no. 11, pp. 12464–12471, 2026. [DOI: 10.1109/LRA.2026.3728324](https://doi.org/10.1109/LRA.2026.3728324). 作者待与正式出版记录核对。

[12] B. Amos and J. Z. Kolter, “OptNet: Differentiable Optimization as a Layer in Neural Networks,” ICML, PMLR 70, pp. 136–145, 2017. [Proceedings](https://proceedings.mlr.press/v70/amos17a.html).

[13] C. Li et al., “BEHAVIOR-1K: A Benchmark for Embodied AI with 1,000 Everyday Activities and Realistic Simulation,” CoRL, PMLR 205, 2023. [Proceedings](https://proceedings.mlr.press/v205/li23a.html).


[14] Y. Nakamura, H. Hanafusa, and T. Yoshikawa, “Task-Priority Based Redundancy Control of Robot Manipulators,” International Journal of Robotics Research, 1987. [DOI: 10.1177/027836498700600201](https://doi.org/10.1177/027836498700600201).

[15] T. Yu, S. Kumar, A. Gupta, S. Levine, K. Hausman, and C. Finn, “Gradient Surgery for Multi-Task Learning,” NeurIPS, 2020. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html).

## 内部实施说明

本研究稿的假设、实验顺序、逐项交付物、决策门槛和所需证据以 [实验路线](paper_3_plan.md) 为准。版本目录只保留冻结模型配方及可复查终态贡献，实时作业状态以工作台为准。旧 Paper V0.3 的恢复 QP 原稿保留于 Git 历史，若后续恢复机制获益明确，可继续复用该方法与实验设计。
