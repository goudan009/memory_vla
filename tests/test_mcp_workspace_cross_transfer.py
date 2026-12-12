import json
import fcntl
from pathlib import Path
import pytest
from workbench.resources.transfers import TransferService,workspace_manifest,target_operation

def fixture(tmp_path):
    root=tmp_path/"project";root.mkdir()
    source=root/"outputs/mcp_files/sample";source.mkdir(parents=True)
    (source/"a.txt").write_text("test")
    (source/"empty").mkdir()
    remote=tmp_path/"remote";(remote/"outputs/mcp_files").mkdir(parents=True)
    service=TransferService(root,{"a100":{"host":"example","paths":{"project":str(remote)}}})
    return service,source,remote

def test_workspace_recipe_immutable_and_existing_backend(tmp_path):
    service,source,remote=fixture(tmp_path)
    plan=service.register_workspace("4090",str(source),"A100")
    assert plan["state"]=="preview"
    assert not service.recipes()
    registered=service.register_workspace("4090",str(source),"A100",plan["identity"])
    recipe=service.recipes()[registered["recipe_id"]]
    assert recipe["workspace_copy"] and recipe["directories"]==["empty"]
    assert recipe["target"].startswith(str(remote/"outputs/mcp_files"))
    stage=Path(target_operation(recipe,"allocate")["staging"])
    (stage/"a.txt").write_text("test")
    assert target_operation(recipe,"publish")["verified_bytes"]==4
    assert (Path(recipe["target"])/"empty").is_dir()
    assert (source/"a.txt").read_text()=="test"
    assert target_operation(recipe,"existing")["status"]=="existing"

def test_workspace_reject_changed_manifest_and_extra_target(tmp_path):
    service,source,remote=fixture(tmp_path)
    plan=service.register_workspace("4090",str(source),"A100")
    (source/"a.txt").write_text("changed")
    with pytest.raises(ValueError,match="manifest changed"):
        service.register_workspace("4090",str(source),"A100",plan["identity"])
    plan=service.register_workspace("4090",str(source),"A100")
    row=service.register_workspace("4090",str(source),"A100",plan["identity"])
    recipe=service.recipes()[row["recipe_id"]]
    stage=Path(target_operation(recipe,"allocate")["staging"])
    (stage/"a.txt").write_text("changed")
    (stage/"extra.txt").write_text("unexpected")
    with pytest.raises(ValueError,match="differs"):
        target_operation(recipe,"publish")
    assert not Path(recipe["target"]).exists()

def test_internal_symlink_and_unconfigured_relay_rejected(tmp_path):
    service,source,remote=fixture(tmp_path)
    (source/"link").symlink_to(source/"a.txt")
    with pytest.raises(ValueError,match="linked"):
        service.register_workspace("4090",str(source),"A100")
    with pytest.raises(ValueError,match="one must be 4090"):
        service.register_workspace("A100",str(source),"A6000")
    internal=source.parent/".mcp-versions";internal.mkdir()
    (internal/"hidden").write_text("backup")
    with pytest.raises(ValueError,match="internal"):
        workspace_manifest(str(internal),[str(source.parent)])

def test_transfer_starting_lease_status(tmp_path):
    service,source,remote=fixture(tmp_path)
    p=service.register_workspace("4090",str(source),"A100")
    row=service.register_workspace("4090",str(source),"A100",p["identity"])
    recipe=service.recipes()[row["recipe_id"]]
    record=service.records/recipe["job_id"];record.mkdir(parents=True)
    (record/"state.json").write_text(json.dumps({"status":"starting"}))
    with (record/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert service.request("status",row["recipe_id"])["status"]=="starting"
    assert service.request("status",row["recipe_id"])["status"]=="interrupted"


def test_file_management_ui_wired_to_native_routes():
    import re
    root=Path(__file__).resolve().parents[1]
    html=(root/"workbench/ui/file_management.html").read_text()
    js=(root/"workbench/ui/file_management.js").read_text()
    api=(root/"workbench/api/server.py").read_text()
    entry=(root/"workbench/ui/registry_storage.js").read_text()
    ids=set(re.findall(r'id="([^"]+)"',html))
    assert set(re.findall(r"\$\('([^']+)'\)",js))<=ids
    assert "'/file-management'" in api and "'/file_management.js'" in api
    assert "window.open('/file-management'" in entry
    assert "'/api/registry/storage'" in js and "'/api/resources/transfers'" in js
    assert "version_restore" in html and "tree-resume" in html


def test_file_management_dom_interactions():
    import shutil
    import subprocess
    node=shutil.which("node")
    if not node:
        pytest.skip("Node runtime not installed in engineering sandbox")
    root=Path(__file__).resolve().parents[1]
    r=subprocess.run([node,"tests/file_management_ui.cjs"],cwd=root,capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stdout+r.stderr

def test_cross_transfer_staging_hidden_from_file_apis(tmp_path):
    from workbench.resources.file_management import operate
    from workbench.resources import tree_transfer
    root=tmp_path/"managed";root.mkdir()
    stage=root/".workbench-transfers";stage.mkdir()
    (stage/"file.txt").write_text("partial")
    def call(op,path):
        return operate({"workspace_roots":[str(root)],"file_request":{"op":op,"path":str(path)}})
    assert call("list",root)["entries"]==[]
    with pytest.raises(ValueError,match="reserved"):
        call("read",stage/"file.txt")
    with pytest.raises(ValueError,match="reserved"):
        tree_transfer.safe(str(stage/"file.txt"),[root])
