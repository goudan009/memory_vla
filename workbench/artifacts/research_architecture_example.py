"""Native-vector reference example, redrawn from the 2026-11-16 presentation p.4.
This describes the old OpenVLA-based MemoryVLA (7-dimensional action), not
the current model. It is an example of drawing quality, not a fixed topology.
No screenshot or bitmap of the architecture is embedded.
"""
from html import escape
import math

NAVY="#001F5F"; INK="#1A2C46"; EDGE="#203B60"; BLUE="#DCEAF5"; GREEN="#E2F1D8"
ORANGE="#FCE8D0"; YELLOW="#FFF0C9"; GRAY="#F2F2F2"; HILITE="#FF8C32"; WIRE="#777C82"; ACTIVE="#00A651"
SERIF="Georgia,Times New Roman,serif"
MATH="Cambria Math,STIX Two Math,DejaVu Serif,serif"

class Drawing:
    def __init__(self): self.a=[]
    def r(self,x,y,w,h,f="white",s=EDGE,sw=1.7,rx=0,dash=None):
        self.a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{s}" stroke-width="{sw}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
    def t(self,x,y,t,fs=23,c=INK,anchor="middle",bold=False,family=None):
        self.a.append(f'<text x="{x}" y="{y}" font-size="{fs}" fill="{c}" text-anchor="{anchor}" font-weight="{700 if bold else 400}"'+(f' font-family="{family}"' if family else '')+'>'+escape(t)+'</text>')
    def p(self,points,c=WIRE,sw=2.2,arrow=True,dash=None):
        self.a.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in points)+f'" fill="none" stroke="{c}" stroke-width="{sw}" stroke-linejoin="round"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
        if arrow:
            (x0,y0),(x,y)=points[-2:]
            d=math.hypot(x-x0,y-y0);ux=(x-x0)/d;uy=(y-y0)/d;a=8;b=4.5
            self.a.append(f'<polygon points="{x},{y} {x-a*ux+b*uy},{y-a*uy-b*ux} {x-a*ux-b*uy},{y-a*uy+b*ux}" fill="{c}"/>')
    def circle(self,x,y,r,f,s="none",sw=1):
        self.a.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{f}" stroke="{s}" stroke-width="{sw}"/>')
    def box(self,x,y,w,h,lines,f=BLUE,hi=False,fs=24):
        if hi:self.r(x-7,y-7,w+14,h+14,"none",HILITE,3,12)
        self.r(x,y,w,h,f,EDGE,1.7,8)
        if isinstance(lines,str):lines=[lines]
        for i,t in enumerate(lines):self.t(x+w/2,y+h/2+(i-(len(lines)-1)/2)*fs*.99+fs*.34,t,fs,INK,family=SERIF)
    def tok(self,x,y,f=BLUE,w=26,h=15,noise=False):
        self.r(x+2,y+2,w,h,"#CFD4DB","none",0,3);self.r(x,y,w,h,f,EDGE,1.4,3)
        if noise:
            for i in range(4):
                for j in range(2):
                    if (i+j)%2==0:self.r(x+2+i*5.4,y+2+j*5.4,5.2,5.2,"#91ACCD","none",0)
    def toks(self,x,y,n,f=BLUE,gap=44,noise=False):
        for i in range(n):self.tok(x+i*gap,y,f,noise=noise)
    def stack(self,x,y):
        for i in range(3):self.r(x+4*i,y+3*i,25,15,"#B9D6EB",EDGE,1.3,3)
    def frame(self,x,y,w,h):self.r(x,y,w,h,"white","#557BA9",1,12)
    def svg(self,w,h):return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Microsoft YaHei,Noto Sans CJK SC,Arial,sans-serif">'+''.join(self.a)+'</svg>'

def architecture_diagram():
    d=Drawing();d.frame(.8,.8,1332,491)
    d.t(26,28,"MemoryVLA 网络架构（OpenVLA 基座，7维动作）",27,NAVY,"start",True)
    # RGB observation icons and robot arm are vector schematics, not recorded samples.
    for j in range(3):
        x=44+j*82;y=69
        d.r(x,y,80,87,"#E9EAE5","#CAD3DD",.7)
        d.r(x+4,y+45,72,38,"#D1D3CA","none",0)
        d.r(x+9,y+7,27,28,"#C1C5B9","#A6A99D",.7,4)
        d.r(x+41,y+12,28,33,"#DDE0D7","#B2B7B0",.7,4)
        d.p([(x+45,y+8),(x+58,y+21),(x+40,y+48),(x+29,y+55)],"#617A83",5,False)
        d.circle(x+34,y+57,7,"#B97C4E");d.circle(x+57,y+68,6,"#7195B2")
        if j!=1:d.t(x+40,y+77,"···",21,INK)
    d.t(165,64,"RGB 观测（示意）",18,"#415C74")
    for y,f,s in [(72,BLUE,"Perceptual token"),(98,GREEN,"Cognitive token"),(123,"#F8FAFC","EOS token")]:
        d.tok(310,y,f);d.t(347,y+14,s,21,INK,"start",family=SERIF)
    d.t(407,176,"Clean the table and",23,INK,family=SERIF)
    d.t(407,201,"push button for count.",23,INK,family=SERIF)
    for pts in [
        [(166,156),(166,177)],[(166,215),(166,230)],[(166,268),(166,294)],
        [(407,203),(407,229)],[(407,268),(407,294)],[(166,311),(166,321)],[(407,311),(407,321)],
        [(61,302),(33,302),(33,431),(76,431)],[(244,430),(278,430)],
        [(528,398),(528,430),(473,430)],[(381,445),(381,465),(662,465),(662,428)],
        [(381,465),(883,465),(883,428)],[(663,250),(663,292)],[(663,319),(663,357)],
        [(758,303),(682,303)],[(754,397),(800,397)],[(883,366),(883,316)],
        [(883,263),(883,210)],[(894,279),(968,279),(968,82),(1024,82)],
        [(908,303),(988,303),(988,229),(1008,229)],
        [(1133,94),(1133,118)],[(1133,147),(1133,166)],[(1133,195),(1133,214)],
        [(1133,243),(1133,262)],[(1133,291),(1133,310)],[(1133,339),(1133,358)],
        [(1133,387),(1133,406)],[(1164,430),(1164,439)],[(1120,455),(1061,455)]]:
        d.p(pts)
    d.p([(883,151),(883,117),(795,117)],ACTIVE,2.6)
    d.box(57,177,218,38,"Vision Encoder");d.box(57,230,218,38,"Projector")
    d.box(303,230,204,38,"Text Tokenizer",ORANGE)
    d.toks(64,294,5,BLUE,45);d.toks(325,294,4,ORANGE,44);d.tok(502,294,"#F8FAFC")
    d.box(52,321,485,63,"Large Language Model",ORANGE,fs=27)
    d.box(76,400,166,60,["Perceptual","Compression"],YELLOW,True,24)
    d.r(281,397,207,48,"white","#9B9B9B",1.7,8,"6 5")
    d.t(384,415,"Working Memory",22,INK,family=SERIF);d.toks(300,423,3,BLUE,45)
    d.tok(444,423,GREEN);d.tok(515,393,GREEN)
    d.r(532,74,261,176,"white","#8C9299",1.8,20)
    d.t(662,99,"Perceptual-Cognitive",24,"#3C7299",family=SERIF)
    d.t(662,126,"Memory Bank",23,INK,family=SERIF)
    d.r(546,133,233,54,BLUE,EDGE,1.5,10)
    d.t(662,151,"Low-Level Details",18,"#478AB4",family=SERIF)
    for x in (562,621,720):d.stack(x,158)
    d.t(693,174,"···",23,INK)
    d.r(546,193,233,49,GREEN,EDGE,1.5,10)
    d.t(662,211,"High-Level Semantics",18,"#629B46",family=SERIF)
    d.toks(560,221,3,"#C2DFAB",51);d.t(709,232,"···",20);d.tok(735,221,"#C2DFAB")
    d.circle(663,303,15,"white","#888D93",1.8)
    d.p([(648,303),(678,303)],WIRE,1.8,False);d.p([(663,288),(663,318)],WIRE,1.8,False)
    d.a.append('<polygon points="718,303 739,295 760,303 739,311" fill="#FCE8D0" stroke="#203B60" stroke-width="1.4"/>')
    d.t(726,337,"Timestep PE",22,INK,family=SERIF)
    d.box(579,366,168,61,["Memory","Retrieval"],YELLOW,True,24);d.t(630,451,"Query",22,INK,family=SERIF)
    d.box(801,366,161,61,["Memory","Gate Fusion"],BLUE,True,24)
    d.r(821,263,119,53,"white","#969DA5",1.4,7,"6 4");d.tok(865,269,GREEN);d.toks(829,292,3,BLUE,39)
    d.box(804,151,154,59,["Memory","Consolidation"],GREEN,False,22)
    d.r(981,53,343,424,"none",HILITE,3.1,18);d.r(997,96,284,305,"#F8F8F8","#9B9B9B",1.5,16)
    d.t(1010,113,"×L",17,INK,"start",family=SERIF)
    d.tok(1028,73,"#C2DFAB");d.toks(1077,73,4,"#FFFFFF",50,True)
    for y,label,fill in [(118,"Cognition Attention",GREEN),(166,"Add & Norm",GRAY),
                         (214,"Perception Attention",BLUE),(262,"Add & Norm",GRAY),
                         (310,"FFN","#D9D9D9"),(358,"Add & Norm",GRAY)]:
        d.box(1010,y,241,29,label,fill,fs=24)
    # Attention-stack arrows must be on top of its background.
    for a,b in [(147,166),(195,214),(243,262),(291,310),(339,358)]:
        d.p([(1133,a),(1133,b)])
    d.p([(1133,94),(1133,118)])
    d.p([(1133,387),(1133,405)])
    for a,b in [(113,181),(199,277),(295,373)]:d.p([(1253,a),(1268,a),(1268,b),(1252,b)],"#888D93",1.5)
    d.p([(1256,412),(1296,412),(1296,80),(1252,80)],WIRE,2,True,"7 5")
    d.a.append('<text x="1306" y="233" font-family="Georgia,serif" font-size="22" fill="#80858B" transform="rotate(90 1306 233)">De-noise</text>')
    d.toks(1076,405,4,"#B5CCEA",48);d.box(1120,439,87,30,"MLP",YELLOW,fs=23)
    d.r(1027,466,35,5,"#7F858B","none",0)
    d.p([(1044,464),(1044,448),(1056,429),(1037,419),(1046,409)],"#A9A8A0",10,False)
    for x,y in [(1044,448),(1056,429),(1037,419),(1046,409)]:d.circle(x,y,5,"#D0CFC7","#6E7377",1)
    return d.svg(1334,493)

def weight_annotations():
    d=Drawing();d.frame(.8,.8,250,491);d.t(125,48,"反向更新权重",27,NAVY,bold=True)
    for i,v in enumerate(["感知压缩模块","记忆检索模块","记忆融合模块","DiT 动作专家"]):
        y=104+i*43;d.circle(30,y-8,3,HILITE);d.t(64,y,v,23,HILITE,"start",True)
    d.p([(17,89),(9,89),(9,233),(17,233)],HILITE,2,False);d.t(125,299,"冻结权重",27,NAVY,bold=True)
    for i,v in enumerate(["视觉编码模块","语言编码模块","LLM 大模型","Memory 库"]):
        y=348+i*43;d.circle(30,y-8,3,"#111111");d.t(64,y,v,23,"#111111","start")
    return d.svg(252,493)

def principle_diagram():
    d=Drawing();xs=[1,335,772,1174];ws=[292,390,357,424]
    names=["双路工作记忆","时间编码 + 交叉注意力检索","门控融合（原论文式 7–8）","记忆合并与动作生成（原论文式 9）"]
    for i,(x,w,n) in enumerate(zip(xs,ws,names)):
        d.r(x,1,w,232,"#FFFFFF","#AABED8",1.6,12);d.r(x+1,2,w-2,49,"#E2EBF6","none",0,9)
        d.circle(x+31,25,19,"#477BB6");d.t(x+31,34,str(i+1),24,"#FFFFFF",bold=True)
        d.t(x+62,32,n,22 if i!=3 else 20,NAVY,"start",True)
    for x in [309,743,1147]:d.p([(x,122),(x+16,122)],"#477BB6",4)
    d.t(146,115,"ℳwk = {pₜ, cₜ}",30,"#111111",family=MATH)
    d.t(26,188,"当前观测与指令提取",20,"#111111","start")
    d.t(26,213,"感知记忆 pₜ 与认知记忆 cₜ。",20,"#111111","start")
    d.t(530,91,"K* = [mᵢˣ + TE(tᵢ)]ᵢ,  V* = [mᵢˣ]ᵢ",23,"#111111",family=MATH)
    d.t(439,151,"Hˣ = softmax (",23,"#111111",family=MATH)
    d.t(589,136,"qˣ (K*)ᵀ",23,"#111111",family=MATH)
    d.p([(530,145),(649,145)],"#222222",1.4,False);d.t(589,170,"√dₓ",23,"#111111",family=MATH)
    d.t(680,151,") Vˣ",23,"#111111",family=MATH);d.t(530,211,"x ∈ {p, c}",24,"#111111",family=MATH)
    d.t(950,102,"gˣ = σ(MLP([x, H⁺]))",25,"#111111",family=MATH)
    d.t(950,155,"x̃ = gˣ ⊙ H⁺ + (1 − gˣ) ⊙ x",23,"#111111",family=MATH)
    d.t(950,211,"x ∈ {p, c}",24,"#111111",family=MATH)
    d.t(1386,90,"i* = arg maxᵢ cos(mᵢˣ, mᵢ₊₁ˣ)",24,"#111111",family=MATH)
    d.t(1280,143,"mᵢˣ ←",24,"#111111",family=MATH);d.t(1410,128,"mᵢˣ + mᵢ₊₁ˣ",23,"#111111",family=MATH)
    d.p([(1335,137),(1485,137)],"#222222",1.4,False);d.t(1410,162,"2",23,"#111111",family=MATH)
    d.t(1386,207,"Aₜ = DiffusionDiT(p̃ₜ, c̃₁)",24,"#111111",family=MATH)
    return d.svg(1600,235)

def example_parameters():
    return {"title":"研究现状","subtitle":"MemoryVLA 网络",
            "diagram_svg":architecture_diagram(),"annotation_svg":weight_annotations(),
            "principles_svg":principle_diagram(),"annotation_fraction":.16,"principles_fraction":.31,
            "notes":"旧版OpenVLA基座MemoryVLA网络，依据2026-11-16原始PPT第4页自主绘制。RGB与机器人为矢量示意，非真实实验记录；公式按原页转写。仅用于绘制质量验收，不代表当前模型。"}
