import base64
import io
import zipfile
import pytest
from workbench.artifacts.research_html_templates import manifest, render, apply
from workbench.artifacts.research_reports import ReportStore, parse
from workbench.artifacts.research_pptx import checked_svg

PNG=base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jM1sAAAAASUVORK5CYII=")
def reference(root):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        for n in ("[Content_Types].xml","ppt/presentation.xml","ppt/_rels/presentation.xml.rels"):
            z.writestr(n,"<x/>")
        for i in (1,2,3):z.writestr(f"ppt/media/image{i}.png",PNG)
        z.writestr("ppt/slides/slide1.xml","<x>利用示教数据最大似然学习模型参数 θ</x>")
    (root/"reference.pptx").write_bytes(buf.getvalue())

def test_dynamic_agenda(tmp_path):
    reference(tmp_path)
    for n in (1,3,4,5,6,7,8,12,17):
        names=[f"研究主题 {i+1}" for i in range(n)]
        result=render(tmp_path,"agenda",{"chapters":names,"active":n})
        h=result["html"]
        assert result["chapter_count"]==n
        assert result["directory_page"]==result["directory_pages"]==(n+6)//7
        assert len(parse(h))==1
        assert names[-1]+"</text>" in h
        assert "模型参数" not in h
        assert h.count("#C00000")==2
        checked_svg(h[h.index("<svg"):h.rindex("</svg>")+6])
    assert "#C00000" not in render(tmp_path,"agenda",{"chapters":["甲","乙"],"active":None})["html"]
    with pytest.raises(ValueError):render(tmp_path,"agenda",{"chapters":["甲"],"active":2})
    h=render(tmp_path,"agenda",{"chapters":["<script>注入</script>"]})["html"]
    assert "<script>" not in h and "&lt;script&gt;" in h

def test_cover_and_apply(tmp_path):
    s=ReportStore(tmp_path);reference(tmp_path)
    m=manifest(tmp_path)
    assert m["templates"]["cover"]["status"]=="approved"
    result=render(tmp_path,"cover",{"title":"近期工作汇报","presenter":"汇报人","date":"2026年12月14日"})
    h=result["html"]
    assert "2026年12月14日" in h
    checked_svg(h[h.index("<svg"):h.rindex("</svg>")+6])
    source="<html><body>"+h+'<section class="slide" data-title="旧目录">old</section></body></html>'
    s.save("test",source,0,"test","2026-12-14")
    m=apply(s,"test",1,2,"agenda",{"chapters":["研究进展","后续计划"],"active":2})
    assert m["latest"]==2
    assert m["versions"][-1]["references"][-1]["parameters"]["active"]==2
    assert s.read("test",1)[2]==source
    assert h in s.read("test",2)[2]
    with pytest.raises(ValueError):apply(s,"test",1,2,"agenda",{"chapters":["过期修改"]})


def test_body_master_free_content(tmp_path):
    reference(tmp_path)
    m=manifest(tmp_path)
    assert m["templates"]["agenda"]["status"]=="approved"
    assert m["templates"]["body"]["status"]=="approved"
    h=render(tmp_path,"body",{"title":"研究进展","subtitle":"任务评价"})["html"]
    assert "— 任务评价 —" in h and "研究进展" in h
    assert "模型参数" not in h and "自由内容区域" not in h
    assert "master-body-clip" not in h
    checked_svg(h[h.index("<svg"):h.rindex("</svg>")+6])
    no_sub=render(tmp_path,"body",{"title":"研究方法"})["html"]
    assert "— " not in no_sub
    svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 464 224"><text x="10" y="20" font-size="12">实测数据</text></svg>'
    result=render(tmp_path,"body",{"title":"实验结果","body_svg":svg,"notes":"讲稿"})
    assert "实测数据" in result["html"] and "translate(8 38)" in result["html"]
    assert parse(result["html"])[0]["notes"]=="讲稿"
    checked_svg(result["html"][result["html"].index("<svg"):result["html"].rindex("</svg>")+6])
    with pytest.raises(ValueError):
        render(tmp_path,"body",{"title":"实验结果","body_svg":svg.replace("464 224","480 270")})


def test_body_master_optional_intro_and_summary(tmp_path):
    reference(tmp_path)
    for pt in (20,22,24):
        for style,background,foreground in (("green","#E2F1D8","#001F5F"),("navy","#001F5F","#FFFFFF")):
            # Continuous text, no explicit breaks.
            for n in (0,1,2,3):
                paragraph="研究进展"*(0 if n==0 else (1 if n==1 else 12 if n==2 else 22))
                if n==3 and pt==20:paragraph="研究进展"*25
                result=render(tmp_path,"body",{"title":"研究进展","intro_text":paragraph,"text_pt":pt,"summary":"本页总结。","summary_style":style})
                assert result["template_revision"]==4
                assert result["line_height"]==1.25
                assert result["intro_line_count"]==n
                h=result["html"]
                tree=checked_svg(h[h.index("<svg"):h.rindex("</svg>")+6])
                assert any(e.get("fill")==background for e in tree.iter())
                footer=next(e for e in tree.iter() if e.text=="本页总结")
                assert footer.get("fill")==foreground and float(footer.get("font-size"))==pt/2
                lines=[e for e in tree.iter() if e.tag.endswith("}text") and e.get("fill")=="#001F5F" and e.text!="本页总结"]
                assert len(lines)==n
                assert "".join(e.text for e in lines)==paragraph
                assert all(float(e.get("font-size"))==pt/2 for e in lines)
                assert all(float(b.get("y"))-float(a.get("y"))==pytest.approx(pt/2*1.25) for a,b in zip(lines,lines[1:]))
                assert 'stroke-dasharray="3 2"' in h
    result=render(tmp_path,"body",{"title":"研究进展","border":False})
    assert result["content_bounds"]==[8,38,464,224]
    assert 'stroke-dasharray="3 2"' not in result["html"]
    with pytest.raises(ValueError):
        render(tmp_path,"body",{"title":"研究进展","intro_text":"字"*200})
    with pytest.raises(ValueError):
        render(tmp_path,"body",{"title":"研究进展","text_pt":18})
    with pytest.raises(ValueError):
        render(tmp_path,"body",{"title":"研究进展","summary":"结论","summary_style":"invalid"})
    legacy=render(tmp_path,"body",{"title":"研究进展","intro_lines":["一","二","三","四"]})
    assert legacy["intro_line_count"]==1
    assert "一 二 三 四" in legacy["html"]


def test_architecture_adaptive_regions(tmp_path):
    reference(tmp_path)
    svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 40"><defs><clipPath id="region"><rect x="0" y="0" width="100" height="40"/></clipPath></defs><g clip-path="url(#region)"><text x="10" y="20" font-size="10">模块</text></g></svg>'
    for side in (None,svg):
        for lower in (None,svg):
            p=dict(title="研究进展",subtitle="网络架构",diagram_svg=svg,annotation_svg=side,principles_svg=lower,
                   intro_text="研究方法说明",summary="本页结论。")
            result=render(tmp_path,"architecture",p)
            assert result["master_revision"]==4 and result["template_revision"]==6
            assert len(result["regions"])==1+bool(side)+bool(lower)
            h=result["html"]
            tree=checked_svg(h[h.index("<svg"):h.rindex("</svg>")+6])
            ids=[e.get("id") for e in tree.iter() if e.get("id")]
            assert len(ids)==len(set(ids))
            assert "arch-diagram-region" in ids
            assert "本页结论。" not in h
            assert "本页结论" in h
            _,_,w,height=result["content_bounds"]
            for x,y,pw,ph in result["regions"].values():
                assert 0<=x and 0<=y and x+pw<=w and y+ph<=height
    with pytest.raises(ValueError):render(tmp_path,"architecture",dict(title="x",diagram_svg=svg,annotation_fraction=.9))
    with pytest.raises(ValueError):render(tmp_path,"architecture",dict(title="x",diagram_svg=svg.replace('viewBox="0 0 100 40"','viewBox="0 0 0 40"')))
    s=ReportStore(tmp_path)
    s.save("arch","<html><body><section class='slide'>old</section></body></html>",0,"Arch","2026-12-14")
    result=apply(s,"arch",1,1,"architecture",dict(title="研究进展",diagram_svg=svg))
    params=result["versions"][-1]["references"][-1]["parameters"]
    assert params["diagram_svg"]["bytes"]==len(svg.encode())
    assert len(params["diagram_svg"]["sha256"])==64
    assert "模块" in s.read("arch")[2]


def test_master_border_options_and_vector_reference(tmp_path):
    pytest.importorskip("matplotlib")
    reference(tmp_path)
    from workbench.artifacts.research_architecture_example import example_parameters
    p=example_parameters()
    for key in ("diagram_svg","annotation_svg","principles_svg"):
        svg=p[key]
        assert "<image" not in svg and "data:image" not in svg
        checked_svg(svg)
    assert "Cognition Attention" in p["diagram_svg"] and "Perception Attention" in p["diagram_svg"]
    for style in ("dashed","solid","none"):
        body_result=render(tmp_path,"body",dict(title="研究进展",border=style))
        h=body_result["html"]
        assert ('stroke="#8AA9C5"' in h)==(style!="none")
        assert ('stroke-dasharray="3 2"' in h)==(style=="dashed")
        assert body_result["template_revision"]==4
        result=render(tmp_path,"architecture",dict(p,border=style))
        assert result["master_revision"]==4
        assert result["template_revision"]==6
        assert len(result["regions"])==3
        h=result["html"]
        assert "Cognition Attention" in h
        checked_svg(h[h.index("<svg"):h.rindex("</svg>")+6])
    with pytest.raises(ValueError):render(tmp_path,"body",dict(title="x",border="invalid"))


def test_component_assembly_and_optional_regions(tmp_path):
    pytest.importorskip("matplotlib")
    import itertools
    from workbench.artifacts.research_diagram_elements import component_example,graph_svg,catalog
    reference(tmp_path)
    p=component_example()
    assert "gate" in catalog()["elements"] and "backward" in catalog()["edge_styles"]
    g=graph_svg(p["graph"])
    assert "<image" not in g and "node-attention" in g and "node-mem_p" in g
    checked_svg(g)
    flags=["show_intro","show_summary","show_annotation","show_principles"]
    for values in itertools.product([False,True],repeat=4):
        opts=dict(zip(flags,values))
        result=render(tmp_path,"architecture",dict(p,**opts))
        assert result["template_revision"]==6 and result["master_revision"]==4
        assert bool(result["intro_line_count"])==opts["show_intro"]
        assert bool(result["summary_line_count"])==opts["show_summary"]
        expected={"diagram"}|{r for r,v in zip(("annotation","principles"),values[2:]) if v}
        assert set(result["regions"])==expected
        assert set(result["fit"])==expected
        h=result["html"]
        checked_svg(h[h.index("<svg"):h.rindex("</svg>")+6])
        _,_,w,height=result["content_bounds"]
        for x,y,pw,ph in result["regions"].values():
            assert x>=0 and y>=0 and pw>0 and ph>0 and x+pw<=w and y+ph<=height
        if len(expected)==1:
            assert next(iter(result["regions"].values()))==[3,3,w-6,height-6]
        slots=list(result["regions"].values())
        for i,(x,y,pw,ph) in enumerate(slots):
            for a,b,c,d in slots[i+1:]:
                assert x+pw<=a or a+c<=x or y+ph<=b or b+d<=y
    bad={"canvas":[100,100],"elements":[{"id":"x","kind":"module","box":[0,0,50,50]}],"edges":[{"from":"x","to":"missing"}]}
    with pytest.raises(ValueError):graph_svg(bad)
    with pytest.raises(ValueError):render(tmp_path,"architecture",dict(p,diagram_svg=g))
    assert manifest(tmp_path)["diagram_components"]["revision"]==2


def test_memoryvla_structured_reference_and_math(tmp_path):
    pytest.importorskip("matplotlib")
    from workbench.artifacts.research_memoryvla_reference import memoryvla_reference
    from workbench.artifacts.research_diagram_elements import graph_svg
    from workbench.artifacts.research_math_elements import math_steps_svg,math_box
    reference(tmp_path)
    p=memoryvla_reference()
    g=graph_svg(p["graph"]);m=math_steps_svg(p["formula_steps"])
    assert len(p["graph"]["elements"])>=40 and len(p["graph"]["edges"])>=30
    assert "Cognition Attention" in g and "Perception Attention" in g
    assert "<image" not in g and "<image" not in m
    assert "data-tex" in m and "sqrt" in m and "softmax" in m and "data-math-font=\"STIX\"" in m
    checked_svg(g);checked_svg(m)
    for style in ("dashed","solid","none"):
        result=render(tmp_path,"architecture",dict(p,border=style))
        assert result["template_revision"]==6
        assert set(result["regions"])=={"diagram","annotation","principles"}
        h=result["html"]
        assert "arch-diagram-node-retr" in h and "softmax" in h
        assert h.count("data:image/png")==1 # only the reference seal
        checked_svg(h[h.index("<svg"):h.rindex("</svg>")+6])
    with pytest.raises(ValueError):render(tmp_path,"architecture",dict(p,show_diagram=False))
    with pytest.raises(ValueError):render(tmp_path,"architecture",{"title":"empty"})
    b=math_box({"matrix":[["a","b"],["c","d"]]})
    assert b.width>0 and b.above>0 and "<path" in b.svg
    assert "frac" in manifest(tmp_path)["math_components"]["expressions"]


def test_responsive_memoryvla_even_typography(tmp_path):
    pytest.importorskip("matplotlib")
    from itertools import product
    from workbench.artifacts.research_memoryvla_reference import memoryvla_reference
    reference(tmp_path)
    p=memoryvla_reference()
    for flags in product((False,True),repeat=4):
        opts=dict(zip(("show_intro","show_summary","show_annotation","show_principles"),flags))
        result=render(tmp_path,"architecture",dict(p,**opts,intro_text="记忆检索与门控融合为动作生成引入历史信息。",summary="根据实际网络结构进行计算"))
        assert result["template_revision"]==6
        for region,meta in result["typography"].items():
            for name,value in meta.items():
                if name.endswith("_pt"):
                    assert isinstance(value,int) and value%2==0
        assert all(v["occupied_fraction"]>=.99 for v in result["fit"].values())
        assert "diagram" in result["regions"]
        h=result["html"]
        checked_svg(h[h.index("<svg"):h.rindex("</svg>")+6])


def test_tex_typography_and_legacy_formula_input():
    pytest.importorskip("matplotlib")
    from workbench.artifacts.research_math_elements import math_box
    from workbench.artifacts.research_tex_math import FONT_POLICY,to_tex
    expr={"tex":r"H^x=\mathrm{softmax}\left(\frac{q^x(K^x)^{\mathsf T}}{\sqrt{d_x}}\right)V^x"}
    b=math_box(expr,20)
    assert b.width>0 and b.above>0 and b.below>0
    assert "<path" in b.svg and "textLength" not in b.svg and "<text " not in b.svg
    assert FONT_POLICY["text_family"]=="Times New Roman"
    assert FONT_POLICY["math_family"]=="STIX"
    legacy=math_box({"row":["δp = ",{"frac":["∂f","∂q"]}," δq"]},20)
    assert "frac" in legacy.svg and "<path" in legacy.svg
    with pytest.raises(ValueError):math_box({"tex":r"\notacommand{x}"})
