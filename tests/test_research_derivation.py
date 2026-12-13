import base64,io,zipfile
import pytest
from workbench.artifacts.research_derivation import fk_example,layout_panel
from workbench.artifacts.research_html_templates import render,manifest
from workbench.artifacts.research_pptx import checked_svg
from workbench.artifacts.research_reports import parse

PNG=base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jM1sAAAAASUVORK5CYII=")

def reference(root):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        for n in ("[Content_Types].xml","ppt/presentation.xml","ppt/_rels/presentation.xml.rels"):z.writestr(n,"<x/>")
        for i in (1,2,3):z.writestr(f"ppt/media/image{i}.png",PNG)
    (root/"reference.pptx").write_bytes(buf.getvalue())

def test_fk_loss_is_vertical_explanation_equation_arrow_sequence(tmp_path):
    reference(tmp_path)
    p=fk_example()
    result=render(tmp_path,"derivation",p)
    assert result["template"]=="derivation" and result["template_revision"]==2
    assert result["layout"]["layout"]=="one_explanation_one_equation_per_step"
    assert result["layout"]["reading_order"]=="top_to_bottom"
    assert result["layout"]["step_count"]==6
    assert result["layout"]["formula_pt"] in (16,18,20,22,24)
    h=result["html"]
    tree=checked_svg(h[h.index("<svg"):h.rindex("</svg>")+6])
    equations=[e.get("data-tex","") for e in tree.iter() if e.get("data-tex")]
    assert len(equations)==6
    assert r"\Delta\boldsymbol{q}" in equations[0]
    assert r"\boldsymbol{J}(\boldsymbol{q}^{*})" in equations[2]
    assert r"\nabla_{\hat{\boldsymbol{q}}}" in equations[4]
    assert r"\nabla_{\boldsymbol{\theta}}" in equations[5]
    assert len([e for e in tree.iter() if e.tag.endswith("}polygon")])==5
    assert "符号定义" in h and "FK-Loss 的梯度" in h
    assert result["layout"]["regions"]["symbols"]
    assert parse(h)[0]["notes"]==p["notes"]

def test_optional_regions_and_right_symbol_rail(tmp_path):
    reference(tmp_path)
    p=fk_example()
    result=render(tmp_path,"derivation",dict(p,show_intro=False,show_summary=False,
        show_symbols=False,show_diagram=False,show_flow=False))
    assert result["intro_line_count"]==0 and result["summary_line_count"]==0
    assert "符号定义" not in result["html"]
    diagram='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 80"><path d="M5 70 L40 30 L90 40" fill="none" stroke="#001F5F" stroke-width="3"/></svg>'
    result=render(tmp_path,"derivation",dict(p,diagram_svg=diagram,show_diagram=True,
        symbol_position="right",show_flow=False))
    tree=checked_svg(result["html"][result["html"].index("<svg"):result["html"].rindex("</svg>")+6])
    assert result["layout"]["diagram_position"]=="right"
    assert result["layout"]["regions"]["diagram"]
    assert result["layout"]["regions"]["symbols"]
    assert "物理意义示意" in result["html"]

def test_optional_computation_flow(tmp_path):
    reference(tmp_path)
    p=fk_example()
    flow={"title":"梯度传播链路","direction":"both","steps":[
        {"label":"FK-Loss"},{"label":"关节角梯度"},{"label":"动作网络参数"}]}
    result=render(tmp_path,"derivation",dict(p,flow=flow,show_flow=True,show_symbols=False))
    tree=checked_svg(result["html"][result["html"].index("<svg"):result["html"].rindex("</svg>")+6])
    assert result["layout"]["regions"]["flow"]
    assert "梯度传播链路" in result["html"]
    assert len([e for e in tree.iter() if e.tag.endswith("}polygon")])>=5

def test_derivation_rejects_ambiguous_or_overdense_input(tmp_path):
    reference(tmp_path)
    p=fk_example()
    with pytest.raises(ValueError):render(tmp_path,"derivation",dict(p,steps=p["steps"][:1]))
    with pytest.raises(ValueError):render(tmp_path,"derivation",dict(p,equation_font_pt=15))
    with pytest.raises(ValueError):render(tmp_path,"derivation",dict(p,symbol_position="left"))
    with pytest.raises(ValueError):layout_panel(916,90,p["steps"],p["symbols"])
    with pytest.raises(ValueError):render(tmp_path,"derivation",dict(p,steps=[dict(p["steps"][0],equation=r"\notACommand{x}")]+p["steps"][1:]))

def test_derivation_manifest_and_shared_font_policy(tmp_path):
    reference(tmp_path)
    spec=manifest(tmp_path)["templates"]["derivation"]
    assert spec["revision"]==2 and spec["status"]=="pending_review"
    assert spec["style"]["layout"]=="vertical_step_equation_arrow"
    assert spec["style"]["formula_sizes"]==[16,18,20,22,24]
