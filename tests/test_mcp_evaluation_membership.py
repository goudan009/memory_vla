import asyncio
import copy
import json
import pytest
from workbench.mcp import operations as m

SHA="a"*64
ID="0123456789ab"
ROW={"state":"complete","checkpoint_sha256":SHA,
     "output":"/nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval022"}
def graph():
    return dict(revision=17,items=[],links=[],styles=[])
def test_membership_matches_only_full_eval_and_original_version():
    g=graph()
    p,_=m.Operations._membership_plan(ROW,ID,g)
    scheme,items=m.Operations._membership_new_scheme(p,g,dict(topic_title="位置 FK",scheme_title="完整任务"))
    assert p["trained_run"]=="b1k2026__v0__v02__train001"
    assert p["step"]==20000
    assert json.loads(items[0]["parent"])==["version","V0.2"]
    g["items"]=items
    g["links"]=[dict(scope="b1k2026",record=json.dumps(["eval","b1k2026","b1k2026/"+ID]),scheme=scheme["id"])]
    p,match=m.Operations._membership_plan(ROW,ID,g)
    assert p["direct_schemes"]==[scheme["id"]] and match(g["links"][0])
    assert len(p["available_schemes"])==1
    p,_=m.Operations._membership_plan(dict(ROW,output=ROW["output"].replace("v02","v04")),ID,g)
    assert not p["available_schemes"]
    with pytest.raises(m.WorkbenchError):
        m.Operations._membership_plan(dict(ROW,stage_protocol="diagnostic-stage-v1"),ID,g)
    with pytest.raises(m.WorkbenchError):
        m.Operations._membership_plan(dict(ROW,state="running"),ID,g)
def test_save_does_not_modify_other_links_and_detects_stale_preview(monkeypatch):
    other={"scope":"b1k2026","record":"[\"eval\",\"b1k2026\",\"other\"]","scheme":"rg-other"}
    g=graph();g["links"].append(other)
    class WB:
        base_url="http://localhost:8765"
        async def _request(self,path):
            assert path=="/api/research-graph"
            return copy.deepcopy(g)
    class Reply:
        status_code=200
        def json(self):return g
    class Client:
        def __init__(self,**kw):pass
        async def __aenter__(self):return self
        async def __aexit__(self,*exc):pass
        async def post(self,path,json):
            assert path=="/api/research-graph"
            assert json["revision"]==g["revision"]
            assert json["links"][0]==other
            g.update(json);g["revision"]+=1
            return Reply()
    monkeypatch.setattr(m.httpx,"AsyncClient",Client)
    class Jobs:
        async def _find(self,kind,job_id):
            assert (kind,job_id)==("evaluation",ID)
            return ROW
    service=object.__new__(m.Operations);service.workbench=WB();service.jobs=Jobs()
    params={"checkpoint_sha256":SHA,"research_membership":{"topic_title":"位置 FK","scheme_title":"完整任务"}}
    async def run():
        p=await service.control("evaluation",ID,"append",params,True,None)
        assert p["status"]=="preview" and len(p["new_nodes"])==2
        g["revision"]+=1
        with pytest.raises(m.WorkbenchError):
            await service.control("evaluation",ID,"append",params,False,p["preview_sha256"])
        p=await service.control("evaluation",ID,"append",params,True,None)
        done=await service.control("evaluation",ID,"append",params,False,p["preview_sha256"])
        assert done["status"]=="complete" and len(g["links"])==2
        assert g["links"][0]==other
    asyncio.run(run())
