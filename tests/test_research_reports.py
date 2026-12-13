import io
import json
from pathlib import Path
import zipfile

import pytest
from workbench.artifacts.research_reports import ReportStore, Conflict, parse
from workbench.api.research_reports import playback

def deck(n=15):
    return '<html><body><div id="stage">'+''.join(
        '<section class="slide" data-title="Page %d" data-notes="note &amp; %d"><svg><text>图 %d</text></svg><video src="data:video/mp4;base64,AAAA"></video></section>'%(i,i,i)
        for i in range(1,n+1))+'</div><script>function go(k){}</script></body></html>'

def test_immutable_pages_and_templates(tmp_path):
    s=ReportStore(tmp_path)
    source=deck()
    assert not s.list()["reports"]
    assert s.save("2026-12-14",source,0,title="工作汇报",date="2026-12-14")["latest"]==1
    assert len(s.detail("2026-12-14")["slides"])==15
    assert s.template()["examples"]["revision"]==1
    assert s.update("2026-12-14",1,12,notes='测试 "讲稿" & <公式>')["latest"]==2
    assert s.detail("2026-12-14")["slides"][11]["notes"]=='测试 "讲稿" & <公式>'
    assert s.read("2026-12-14",1)[2]==source
    newer=s.read("2026-12-14",2)[2]
    a,b=parse(source),parse(newer)
    for i in range(15):
        if i!=11:
            assert source[a[i]["start"]:a[i]["end"]]==newer[b[i]["start"]:b[i]["end"]]
    with pytest.raises(Conflict):
        s.update("2026-12-14",1,2,notes="stale")
    assert s.restore("2026-12-14",1,2)["latest"]==3
    assert s.read("2026-12-14")[2]==source

def test_paged_html_and_validation(tmp_path):
    s=ReportStore(tmp_path)
    with pytest.raises(ValueError):
        s.save("2026-12-14",deck(14),0,title="x",date="2026-12-14")
    with pytest.raises(ValueError):
        s.save("../evil",deck(),0,title="x",date="2026-12-14")
    s.save("2026-12-14",deck(),0,title="x",date="2026-12-14")
    a=s.page("2026-12-14",1,1,limit=20)
    b=s.page("2026-12-14",1,1,offset=a["next_offset"])
    assert a["html"]+b["html"]==s.page("2026-12-14",1,1)["html"]
    with pytest.raises(ValueError):
        s.update("2026-12-14",1,2,slide_html=deck(2))
    assert s.manifest("2026-12-14")["latest"]==1

def test_reference_locked_and_playback_bridge(tmp_path):
    s=ReportStore(tmp_path)
    def pptx(value):
        f=io.BytesIO()
        with zipfile.ZipFile(f,"w") as z:
            z.writestr("[Content_Types].xml","<Types/>")
            z.writestr("ppt/presentation.xml",value)
        return f.getvalue()
    data=pptx("<presentation/>")
    s.reference(data)
    assert s.template()["reference_available"]
    assert (tmp_path/"reference.pptx").read_bytes()==data
    with pytest.raises(Conflict):
        s.reference(pptx("changed"))
    rendered=playback(deck())
    assert "research-report-go" in rendered and "e.source===parent" in rendered
    assert len(parse(rendered))==15
