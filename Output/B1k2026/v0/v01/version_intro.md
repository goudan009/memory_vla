# V0.1｜运动学结构与相机射线残差

## 科学问题
原生动作专家缺少显式机器人运动链和视觉射线关联，探索结构化本体与视觉条件能否提高操作定位和动作生成。

## 输入 → 计算 → 输出
当前物理状态 q、URDF 拓扑、相机标定、视觉 token V。由 FK 得到各关节/连杆位姿 T_i；计算相邻节点相对变换并双向传递特征；通过相机射线几何偏置检索图像特征，将节点及全局上下文映射到对应动作通道，在原生流速度上增加零初始化残差。

## 核心公式
T_ij=T_i⁻¹T_j。
x'_i=LN(x_i+(W_local x_i+Σm_ij)/degree_i)。
对于节点位置 p_i 与射线 (o_s,d_s)，e=p_i−o_s，l=e·d_s，r=‖e−ld_s‖。
b_is=gφ(l/‖e‖,log(1+‖e‖),asinh(l),log(1+r))。
α_is=softmax_s(Q_iK_sᵀ/√d+b_is)，z_i=Σα_is V_s。
ŵ=w_native+Δwφ(z_i,全局上下文,DiT隐藏状态,带噪动作,τ)。
训练沿用 L_FM；推理也计算几何残差。无效或 dropout 状态下旁路残差，非有效动作列保持原样。

## 实现与边界
benchmarks/b1k2026/kinematic_spatial_residual.py；不是重建三维物体或 SLAM，不是额外 FK loss。历史几何标定及科学表现以具体评估为准，不宣称已提高成功率。
