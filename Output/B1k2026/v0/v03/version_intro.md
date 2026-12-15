# V0.3｜运动学引导视觉 token 残差

## 科学问题
模型可能过度依赖本体状态，视觉变化对生成动作的影响不足。通过当前手部和相机的相对几何增强已有视觉 token，探索更可靠的视觉定位。

## 输入 → 计算 → 输出
当前原始状态、相机射线 (o,d)、左右手 FK 位姿 (R_h,t_h)、原生视觉 token V。把射线转换到左右手坐标系，拼接18维几何输入，经过轻量 MLP 形成视觉残差，送入原生动作专家。

## 核心公式
o_h=R_hᵀ(o−t_h)，d_h=R_hᵀd。
g=[o,d,o_L,d_L,o_R,d_R]∈R¹⁸。
ΔV=W₂ SiLU(W₁g+b₁)，W₂ 初始为0。
V'=V+ΔV（仅有效图像 token；文字、padding、状态 dropout 不改变）。
ŵ=fθ(Aτ,τ,V',q,L)，L=L_FM。

## 实现与边界
kinematic_visual_encoding.py、kinematic_visual_overlay.py。训练与推理均需观测几何；不增加 token，不替换 attention，不使用目标真值和点云。代码中的 paired_fk_response_loss 是尚需独立真实配对证据的候选，不是当前注册训练配方。推理与效果须以实际验收为准。
