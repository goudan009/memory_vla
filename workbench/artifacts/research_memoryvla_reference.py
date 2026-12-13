"""Structured redraw of the 2026-11-16 MemoryVLA p.4.

The node and edge specification, rather than a pre-drawn SVG, is the only
source of the network diagram. All primitives come from the common catalog.
This reproduces the old reference's semantics, not today's GR00T model.
"""
def memoryvla_reference():
    graph={"canvas":[1334,470],"elements":[],"edges":[]}
    def n(id,kind,box,label="",role="neutral",**kw):
        graph["elements"].append(dict(id=id,kind=kind,box=box,label=label,role=role,**kw))
    def e(a,b,fp="right",tp="left",via=None,style="forward",**kw):
        graph["edges"].append(dict({"from":a,"to":b,"from_port":fp,"to_port":tp,"via":via or [],"style":style},**kw))
    # Labels, inputs and two modality streams.
    n("model_caption","text",[18,2,625,26],"MemoryVLA（OpenVLA 基座，7维动作）")
    n("obs","observation",[42,36,230,86],"RGB 观测（示意）","vision")
    n("lang","text",[300,74,206,45],"Clean the table and")
    n("lang2","text",[300,99,206,37],"push button for count.")
    n("leg_p","token",[310,37,22,12],"","vision");n("leg_pt","text",[338,31,166,24],"Perceptual token")
    n("leg_c","token",[310,54,22,12],"","memory");n("leg_ct","text",[338,48,166,24],"Cognitive token")
    n("leg_e","token",[310,71,22,12],"","white");n("leg_et","text",[338,65,166,24],"EOS token")
    n("vision","module",[42,135,230,38],"Vision Encoder","vision",state="frozen")
    n("proj","module",[42,185,230,38],"Projector","vision")
    n("tokenizer","module",[300,185,206,38],"Text Tokenizer","language",state="frozen")
    n("vt","tokens",[54,237,205,18],"","vision",count=5)
    n("lt","tokens",[307,237,190,18],"","language",count=5,token_roles=["language"]*4+["white"])
    n("llm","module",[36,270,476,59],"Large Language Model","language",state="frozen")
    n("compress","module",[55,353,172,55],"Perceptual\nCompression","gate",state="trainable")
    n("work","group",[249,352,217,58],"Working Memory","neutral")
    n("wp","tokens",[261,379,112,16],"","vision",count=3)
    n("wc","token",[397,379,28,16],"","memory")
    n("ct","token",[481,345,26,16],"","memory")
    # Perceptual/cognitive memory with distinct storage forms.
    n("bank","group",[538,37,264,184],"","memory")
    n("bank_title","text",[549,39,242,32],"Perceptual-Cognitive Memory Bank","memory")
    n("p_group","module",[550,74,240,61],"","vision")
    n("p_title","text",[555,76,230,20],"Low-Level Details","vision")
    n("p1","stack",[567,103,43,24],"","vision",count=3)
    n("p2","stack",[631,103,43,24],"","vision",count=3)
    n("p_dots","text",[684,102,38,24],"···")
    n("p3","stack",[730,103,43,24],"","vision",count=3)
    n("c_group","module",[550,146,240,61],"","memory")
    n("c_title","text",[555,150,230,20],"High-Level Semantics","memory")
    n("c1","tokens",[565,179,211,18],"","memory",count=5)
    n("plus","sum",[653,242,34,34])
    n("pe","position",[724,249,43,20],"PE","language")
    n("pe_caption","text",[680,278,125,27],"Timestep PE")
    n("retr","module",[554,322,190,62],"Memory\nRetrieval","gate",state="trainable")
    n("query","text",[585,389,120,22],"Query")
    n("fusion","gate",[817,322,167,62],"Memory\nGate Fusion","vision",state="trainable")
    n("fused","group",[833,233,136,63],"","neutral")
    n("fc","token",[886,240,30,17],"","memory")
    n("fp","tokens",[845,267,110,17],"","vision",count=3)
    n("consolidate","module",[817,123,167,62],"Memory\nConsolidation","memory")
    # Detailed DiT layer stack, residuals and denoising path.
    n("dit","group",[1003,15,320,432],"DiT Action Expert","action",state="trainable")
    n("din","tokens",[1033,46,235,18],"","vision",count=5,token_roles=["memory"]+["white"]*4)
    n("repeat","group",[1019,72,280,280],"× L","neutral")
    for id,y,label,role,kind in [
        ("ca",93,"Cognition Attention","memory","attention"),
        ("norm1",137,"Add & Norm","neutral","norm"),
        ("pa",181,"Perception Attention","vision","attention"),
        ("norm2",225,"Add & Norm","neutral","norm"),
        ("ffn",269,"FFN","neutral","module"),
        ("norm3",313,"Add & Norm","neutral","norm")]:
        n(id,kind,[1034,y,237,31],label,role)
    n("dout","tokens",[1071,364,193,19],"","action",count=4)
    n("mlp","module",[1127,409,98,28],"MLP","gate")
    n("robot","robot",[1024,385,50,58])
    n("denoise","text",[1270,359,48,23],"De-noise")
    # Only source-grounded topology. Waypoints reproduce the reference routes.
    e("obs","vision","bottom","top");e("vision","proj","bottom","top");e("proj","vt","bottom","top")
    e("lang2","tokenizer","bottom","top");e("tokenizer","lt","bottom","top")
    e("vt","llm","bottom","top",to_anchor=[.25,0]);e("lt","llm","bottom","top",to_anchor=[.77,0])
    e("vt","compress","left","left",via=[[20,246],[20,380]])
    e("compress","wp");e("llm","ct","bottom","top",from_anchor=[.96,1])
    e("ct","wc","bottom","right",via=[[494,387]])
    e("wp","retr","bottom","bottom",via=[[317,433],[649,433]])
    e("wc","fusion","bottom","bottom",via=[[411,433],[900,433]])
    e("bank","plus","bottom","top");e("pe","plus","left","right");e("plus","retr","bottom","top")
    e("retr","fusion");e("fusion","fp","top","bottom")
    e("fc","consolidate","top","bottom");e("consolidate","bank","top","right",via=[[900,61],[814,61],[814,129]],style="update")
    e("fc","din","right","left",via=[[994,248],[994,55]])
    e("fp","pa","right","left",via=[[997,276],[997,196]])
    e("din","ca","bottom","top")
    for a,b in zip(("ca","norm1","pa","norm2","ffn"),("norm1","pa","norm2","ffn","norm3")):e(a,b,"bottom","top")
    e("norm3","dout","bottom","top");e("dout","mlp","bottom","top")
    e("mlp","robot","left","right",via=[[1092,423]])
    for a,b,y0,y1 in [("ca","norm1",108,152),("pa","norm2",196,240),("ffn","norm3",284,328)]:
        e(a,b,"right","right",via=[[1286,y0],[1286,y1]],style="residual")
    e("dout","din","right","right",via=[[1311,374],[1311,55]],style="residual")
    def row(*v):return {"row":list(v)}
    def sub(a,b):return {"sub":[a,b]}
    def sup(a,b):return {"sup":[a,b]}
    def sc(a,b,c):return {"scripts":[a,b,c]}
    def frac(a,b):return {"frac":[a,b]}
    m=sc("m","i","x");mnext=sc("m","i+1","x")
    equations={"direction":"forward","widths":[.82,1.10,1,1.18],"steps":[
        {"title":"双路工作记忆","equations":[row(sub("ℳ","wk")," = {",sub("p","t"),", ",sub("c","t"),"}")],
         "explanations":["当前观测与指令提取","感知记忆 pₜ 与认知记忆 cₜ。"]},
        {"title":"时间编码 + 交叉注意力检索","equations":[
             row(sup("K","*")," = ",sub(row("[",m," + TE(",sub("t","i"),")]"),"i"),",  ",sup("V","*")," = ",sub(row("[",m,"]"),"i")),
             row(sup("H","x")," = softmax",{"parens":frac(row(sup("q","x")," ",sup(row("(",sup("K","x"),")"),"T")),{"sqrt":sub("d","x")})}," ",sup("V","x")),
             "x ∈ {p, c}"]},
        {"title":"门控融合（原页式 7–8）","equations":[
             row(sup("g","x")," = σ(MLP([x, ",sup("H","+"),"]))"),
             row("x̃ = ",sup("g","x")," ⊙ ",sup("H","+")," + (1 − ",sup("g","x"),") ⊙ x"),
             "x ∈ {p, c}"]},
        {"title":"记忆合并与动作生成（原页式 9）","equations":[
             row(sup("i","*")," = ",sub("arg max","i")," cos(",m,", ",mnext,")"),
             row(m," ← ",frac(row(m," + ",mnext),"2")),
             row(sub("A","t")," = DiffusionDiT(",sub("p̃","t"),", ",sub("c̃","1"),")")]}
    ]}
    return {"title":"研究现状","subtitle":"MemoryVLA 网络",
            "graph":graph,"weights":{"trainable":["感知压缩模块","记忆检索模块","记忆融合模块","DiT 动作专家"],
                 "frozen":["视觉编码模块","语言编码模块","LLM 大模型","Memory 库"]},
            "formula_steps":equations,"annotation_fraction":.16,"principles_fraction":.34,
            "border":"solid","notes":"依据2026-11-16原始PPT第4页自主复绘，旧版OpenVLA基座7维动作。输入观测、机器人为示意；权重和公式按原页转写，不代表当前模型。"}
