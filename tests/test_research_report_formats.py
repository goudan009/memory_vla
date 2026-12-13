import asyncio
import io
import zipfile
import pytest

from workbench.artifacts.research_reports import ReportStore, Conflict
from workbench.artifacts.research_pptx import inspect,select_native,export_html,checked_svg,dependencies,P,R,A,PKG
from workbench.artifacts.research_report_data import evaluation_snapshot,insert_snapshot

def minimal_pptx():
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        z.writestr("[Content_Types].xml","<Types/>")
        z.writestr("ppt/presentation.xml",f'<p:presentation xmlns:p="{P}" xmlns:r="{R}"><p:sldIdLst><p:sldId id="256" r:id="rId1"/><p:sldId id="257" r:id="rId2"/></p:sldIdLst><p:sldSz cx="12192000" cy="6858000"/></p:presentation>')
        z.writestr("ppt/_rels/presentation.xml.rels",f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{R}/slide" Target="slides/slide1.xml"/><Relationship Id="rId2" Type="{R}/slide" Target="slides/slide2.xml"/></Relationships>')
        for n in (1,2):
            z.writestr(f"ppt/slides/slide{n}.xml",f'<p:sld xmlns:p="{P}" xmlns:a="{A}"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>原始页 {n}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>')
    return buf.getvalue()

SVG='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 270"><rect width="480" height="270" fill="white"/><text x="10" y="24" font-size="20" fill="#00468c">Editable text</text></svg>'
HTML='<html><body><section class="slide" data-title="One" data-notes="speaker notes">'+SVG+'</section></body></html>'

def test_native_archive_roundtrip_and_select(tmp_path,monkeypatch):
    monkeypatch.setattr("workbench.artifacts.research_pptx.rendered_preview",lambda data,info:None)
    data=minimal_pptx()
    assert inspect(data)["pages"]==2
    sel=select_native(data,[2,1])
    assert [s["title"] for s in inspect(sel)["slides"]]==["原始页 2","原始页 1"]
    assert select_native(data,[1,2])==data
    with zipfile.ZipFile(io.BytesIO(sel)) as a,zipfile.ZipFile(io.BytesIO(data)) as b:
        for name in b.namelist():
            if name!="ppt/presentation.xml": assert a.read(name)==b.read(name)
    s=ReportStore(tmp_path)
    m=s.import_pptx("native",data,0,"Old","2026-11-16")
    assert m["versions"][0]["format"]=="pptx"
    assert m["versions"][0]["preview_mode"]=="text_outline"
    assert s.pptx_export("native")==data
    assert inspect(s.pptx_export("native",pages=[2]))["pages"]==1
    with pytest.raises(ValueError):s.update("native",1,1,notes="must not edit preview")
    s.import_pptx("native",sel,1)
    assert s.native("native",1)==data
    assert s.native("native",2)==sel
    s.restore("native",1,2)
    assert s.native("native")==data
    with pytest.raises(Conflict):s.import_pptx("native",data,1)

def test_external_svg_rejected():
    for body in ['<image href="https://example.org/a.png"/>','<script>alert(1)</script>','<rect fill="url(file:///etc/passwd)"/>']:
        with pytest.raises(ValueError):checked_svg('<svg xmlns="http://www.w3.org/2000/svg">'+body+'</svg>')

def test_html_hybrid_and_native_base():
    d=dependencies()
    print("conversion dependencies:",d)
    if not d["python_pptx"] or not d["cairosvg"]:
        pytest.skip("optional export runtime is not installed")
    from pptx import Presentation
    data=export_html(HTML)
    prs=Presentation(io.BytesIO(data))
    assert len(prs.slides)==1
    assert any(s.has_text_frame and s.text=="Editable text" for s in prs.slides[0].shapes)
    assert "speaker notes" in prs.slides[0].notes_slide.notes_text_frame.text
    base=Presentation()
    base.slide_width=12192000;base.slide_height=6858000
    for i in range(3):
        slide=base.slides.add_slide(base.slide_layouts[6])
        slide.shapes.add_textbox(0,0,1000000,1000000).text=f"Old {i+1}"
    b=io.BytesIO();base.save(b)
    out=export_html(HTML,base=b.getvalue(),base_pages=[3,1])
    prs=Presentation(io.BytesIO(out))
    assert len(prs.slides)==3
    assert prs.slides[0].shapes[0].text=="Old 3"
    assert prs.slides[1].shapes[0].text=="Old 1"
    assert any(s.has_text_frame and s.text=="Editable text" for s in prs.slides[2].shapes)

class Native:
    def __init__(self,mismatch=False):self.mismatch=mismatch
    async def detail(self,kind,jid):
        assert kind=="evaluation"
        k=1 if jid=="test001" else 2
        return {"ok":True,"job":{"id":jid,"state":"complete","checkpoint_sha256":"a"*64,
             "checkpoint":"/v02/train001/step020000/checkpoint","task_id":"task40",
             "evaluation_capture":"capture1","evaluation_stage_ids":["grasp"],
             "evaluation_condition":None,"evaluation_budget_steps":3000,
             "control_mode":"temporal_ensemble","evaluation_purpose":"抓袋",
             "metrics":{"episodes_valid":2,"episodes_successful":k,"protocol":"diagnostic-stage-v1"},
             "episodes":[{"seed":42,"valid":True,"sequence_success":True,"steps":50},
                         {"seed":44 if self.mismatch and k==2 else 43,"valid":True,"sequence_success":k==2,"steps":60}]}}

def test_real_snapshot_contract(tmp_path):
    s=ReportStore(tmp_path)
    s.save("report",HTML,0,"Report","2026-12-14")
    snap=asyncio.run(evaluation_snapshot(Native(),["test001","test002"]))
    assert [r["success"] for r in snap["rows"]]==[1,2]
    with pytest.raises(ValueError):
        asyncio.run(evaluation_snapshot(Native(True),["test001","test002"]))
    m=asyncio.run(insert_snapshot(s,Native(),"report",1,1,["test001","test002"]))
    assert m["latest"]==2
    assert m["versions"][-1]["references"][0]["sha256"]==snap["sha256"]
    assert "1/2" in s.read("report")[2] and "2/2" in s.read("report")[2]
    assert s.read("report",1)[2]==HTML
