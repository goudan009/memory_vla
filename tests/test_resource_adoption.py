import json
from pathlib import Path
import threading
import pytest
from workbench.resources.resource_adoption import adopt
from workbench.resources.tree_transfer import atomic

ID="resource:"+"a"*20
TRANSFER="b"*64

class Service:
    def __init__(self,root):
        self.project=root
        self.record=root/"outputs/registry_resources.json"
        self.record.parent.mkdir()
        self.lock=threading.Lock()
        self.source=str(root/"dataset")
        self.target=str(root/"outputs/mcp_files/dataset")
        Path(self.source).mkdir()
        (Path(self.source)/"sample").write_text("source retained")
        self.before={"id":ID,"host":"4090","path":self.source,"kind":"dataset","registered":True,"name":"fixture"}
        self.other={"id":"resource:"+"c"*20,"host":"4090","path":str(root/"other"),"kind":"weights","registered":True}
        atomic(self.record,[self.before,self.other])
        self.attest=True
    def registered(self):
        return json.loads(self.record.read_text())
    def request(self,host,payload):
        if not self.attest: raise ValueError("destination changed")
        assert payload["file_request"]["token"]==TRANSFER
        return dict(state="attested",token=TRANSFER,source_id=ID,source=self.source,destination=self.target,
                    content_manifest_sha256="d"*64,source_inventory_sha256="e"*64,destination_inventory_sha256="f"*64)
    def call(self,**kw):
        return adopt(self,"4090",dict(op="resource_adopt",path=self.source,source_id=ID,transfer_token=TRANSFER,**kw))

def test_adopt_preserves_id_and_source(tmp_path):
    s=Service(tmp_path)
    p=s.call(preview=True)
    assert s.registered()[0]==s.before
    r=s.call(preview=False,token=p["token"])
    assert r["state"]=="complete" and r["source_retained"]
    assert s.registered()[0]["path"]==s.target
    assert s.registered()[0]["id"]==ID and s.registered()[1]==s.other
    assert (Path(s.source)/"sample").read_text()=="source retained"
    assert s.call(preview=False,token=p["token"])["state"]=="complete"

def test_changed_destination_and_registration_refuse(tmp_path):
    s=Service(tmp_path)
    p=s.call(preview=True)
    s.attest=False
    with pytest.raises(ValueError,match="destination changed"):
        s.call(preview=False,token=p["token"])
    assert s.registered()[0]==s.before
    s.attest=True
    atomic(s.record,[dict(s.before,name="new generation"),s.other])
    with pytest.raises(ValueError,match="preview changed"):
        s.call(preview=False,token=p["token"])

def test_lost_final_receipt_and_later_edit(tmp_path,monkeypatch):
    s=Service(tmp_path)
    p=s.call(preview=True)
    from workbench.resources import resource_adoption as m
    original=m.atomic
    def fail(path,value):
        if isinstance(value,dict) and value.get("state")=="complete":
            raise OSError("lost final receipt")
        return original(path,value)
    monkeypatch.setattr(m,"atomic",fail)
    with pytest.raises(OSError,match="lost"):
        s.call(preview=False,token=p["token"])
    req=dict(op="resource_adopt_status",path=s.source,source_id=ID,transfer_token=TRANSFER,token=p["token"])
    assert adopt(s,"4090",req)["state"]=="complete"
    rows=s.registered()
    rows[0]["name"]="later edit"
    original(s.record,rows)
    assert adopt(s,"4090",req)["state"]=="conflict"
    assert s.call(preview=False,token=p["token"])["state"]=="conflict"
    assert s.registered()[0]["name"]=="later edit"
