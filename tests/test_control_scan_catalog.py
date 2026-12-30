import json
import pytest
from workbench.resources.control_scans import scan_catalog

def test_empty_and_reject_traversal(tmp_path):
    assert scan_catalog(tmp_path)["available"] is False
    with pytest.raises(ValueError):
        scan_catalog(tmp_path,40,"../secret")

def test_registered_report(tmp_path):
    root=tmp_path/"outputs"/"b1k2026_control_scope";root.mkdir(parents=True)
    d={k:[] for k in ("stage_options","scopes","summary","limitations")}
    d.update(schema="physical23-candidate-scan-v1",task_id=40,source_episodes=200,
             registry_sha256="r",manifest_sha256="m",scanner_sha256="s",scope_sha256="c",
             native_horizon=16,thresholds={},threshold_units="native",
             training_ready=False,execution_verified=False,records=[{"internal":1}])
    (root/"task040-scan-v001.json").write_text(json.dumps(d))
    r=scan_catalog(tmp_path)
    assert r["available"] and r["source_episodes"]==200 and "records" not in r
    assert "gripper_timing" not in r
    d["gripper_timing"]={"schema":"demonstration-gripper-timing-v1","summary":[]}
    (root/"task040-scan-v002.json").write_text(json.dumps(d))
    assert scan_catalog(tmp_path)["gripper_timing"]==d["gripper_timing"]
    assert scan_catalog(tmp_path,41)["available"] is False
    d["training_ready"]=True
    (root/"task040-scan-v002.json").write_text(json.dumps(d))
    with pytest.raises(ValueError):scan_catalog(tmp_path)
    assert scan_catalog(tmp_path,40,"task040-scan-v001")["training_ready"] is False
