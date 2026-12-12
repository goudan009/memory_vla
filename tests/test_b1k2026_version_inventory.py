import json
from pathlib import Path
import pytest
from benchmarks.b1k2026.version_registry import version_roots,REGISTERED_VERSIONS,version_folder,catalog_status
from benchmarks.b1k2026.identity import run_id,parse_run_id
from benchmarks.b1k2026.research_inventory import checkpoint_purpose,organize_baselines
from benchmarks.b1k2026.inference.workbench import NativeInferenceManager

def test_registered_paths_and_explicit_runtime_state(tmp_path):
    assert set(REGISTERED_VERSIONS)=={"V_0_0","V_0_1","V_0_2","V_0_3"}
    assert {p.name for p in version_roots(tmp_path)}=={"v00","v01","v02","v03"}
    for version in REGISTERED_VERSIONS:
        assert parse_run_id(run_id(1,version_folder(version)))["model_version_id"]==version
    assert not catalog_status("V_0_3")["launch_ready"]
    with pytest.raises(ValueError):
        version_folder("V_0_4")

def test_catalog_includes_v03_without_claiming_runtime_acceptance(tmp_path,monkeypatch):
    class Launch:
        root=tmp_path
        def _v12_config(self):
            return {"checkpoint":tmp_path/"absent","checkpoint_sha256":"a"*64,
                    "upstream":tmp_path,"python":tmp_path/"python"}
    for version,folder in (("V_0_0","v00"),("V_0_3","v03")):
        run=run_id(1,folder)
        job=tmp_path/"Output/B1k2026/v0"/folder/"train001"
        point=job/"step020000/checkpoint"
        point.mkdir(parents=True)
        (job/"job.json").write_text(json.dumps({"run_id":run}))
        (point/"b1k2026_training.json").write_text(json.dumps(dict(
            run_id=run,version=version,complete=True,optimizer_step=20000,
            tasks=[40],language_mode="task_description",checkpoint_sha256="a"*64)))
    bad=tmp_path/"Output/B1k2026/v0/v00/train002/step020000/checkpoint"
    bad.mkdir(parents=True)
    (bad/"b1k2026_training.json").write_text("invalid json")
    manager=NativeInferenceManager(Launch())
    monkeypatch.setattr(manager,"_gpus",lambda:[])
    result=manager.options()
    assert {x["version"] for x in result["checkpoints"]}=={"V_0_0","V_0_3"}
    assert not next(x for x in result["checkpoints"] if x["version"]=="V_0_3")["launch_ready"]
    assert len(result["checkpoint_catalog_issues"])==1

def test_baseline_lineage_and_exact_evaluation_links():
    run=run_id(9)
    parent="/repo/Output/B1k2026/v0/v00/train009"
    main=parent+"/step020000/checkpoint"
    phase=parent+"/continuations/correction001/step030000/checkpoint"
    assert checkpoint_purpose(run,main,20000)["retention"]=="keep"
    assert checkpoint_purpose(run,phase,30000)["retention"]=="archive_candidate"
    report=organize_baselines([{"id":run},{"id":run+"__correction001"}],
        [{"id":"eval1","checkpoint":main,"notes":"grasp"}],
        [{"run_id":run,"path":main,"optimizer_step":20000},{"run_id":run,"path":phase,"optimizer_step":30000}])
    row=report["runs"][0]
    assert len(row["training"])==2
    assert row["checkpoints"][0]["known_evaluation_references"]==["eval1"]
    assert row["checkpoints"][1]["known_evaluation_references"]==[]
    assert not report["cleanup_authorized"]


def test_unknown_registered_runtime_and_training_hook_fail_closed(monkeypatch):
    from benchmarks.b1k2026 import version_registry as registry
    monkeypatch.setitem(registry.VERSION_SPECS,"V_0_4",{"folder":"v04","runtime":"future","training_validator":"future"})
    assert not registry.catalog_status("V_0_4")["launch_ready"]
    with pytest.raises(ValueError,match="not implemented"):
        registry.validate_registered_training("V_0_4",{},"a100")
