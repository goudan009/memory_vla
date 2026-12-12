import json
from pathlib import Path
from workbench.resources.resource_dependencies import references,audit,report_processes

def test_structured_path_boundary(tmp_path):
    p=tmp_path/"data"
    obj={"request":{"dataset":str(p),"nested":[str(p/"episode"),str(tmp_path/"dataset_extra")]},
         "notes":str(p),"log":str(p),"similar":str(tmp_path/"data-other")}
    assert references(obj,p)==["request.dataset","request.nested[0]"]

def test_training_plan_active_and_historical(tmp_path,monkeypatch):
    from workbench.resources import resource_dependencies as m
    target=tmp_path/"data";target.mkdir()
    for i,state in enumerate(("running","complete","failed"),1):
        folder=tmp_path/"Output/B1k2026/v0/v00"/f"train{i:03}"
        folder.mkdir(parents=True)
        (folder/"job.json").write_text(json.dumps({"run_id":f"run{i}","request":{"data_manifest":{"root":str(target)}}}))
        (folder/"status.json").write_text(json.dumps({"state":state}))
    monkeypatch.setattr(m,"report_processes",lambda path:dict(owned_processes_checked=1,process_references=[],process_read_errors=0))
    r=audit({"path":str(target),"project":str(tmp_path),"training":str(tmp_path/"legacy")})
    assert r["training_records_checked"]==3 and r["training_reference_count"]==3
    assert [x["classification"] for x in r["training_references"]]==["potentially_active","historical","historical"]
    assert not r["cleanup_authorized"]

def test_process_arguments_and_fd_without_raw_content(tmp_path):
    proc=tmp_path/"proc";proc.mkdir()
    target=tmp_path/"data";target.mkdir()
    item=proc/"12345";item.mkdir()
    (item/"cmdline").write_bytes(b"python\0--dataset="+str(target).encode()+b"\0--private=hidden\0")
    (item/"fd").mkdir()
    (item/"fd/3").symlink_to(target/"sample")
    r=report_processes(target,proc)
    assert r["process_references"]==[{"pid":12345,"evidence":["argument","open_file"]}]
    assert "hidden" not in json.dumps(r)
