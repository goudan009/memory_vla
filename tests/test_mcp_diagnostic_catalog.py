import unittest
from workbench.mcp.diagnostic_catalog import list_recipes,resolve,RECIPES

class CatalogTest(unittest.TestCase):
    def test_data_recipe_fixed(self):
        cfg=resolve("action_distribution","validation")
        self.assertEqual(cfg["script_args"],["--split","validation"])
        self.assertEqual(cfg["data_id"],"task40_native")
        self.assertEqual(cfg["runtime_profile"],"gr00t_cpu")
        with self.assertRaises(ValueError):
            resolve("action_distribution","../tmp")
    def test_full_raw_action_recipe(self):
        cfg=resolve("full_action_distribution","train")
        self.assertEqual(cfg["script_args"],["--split","train"])
        self.assertEqual(cfg["artifacts"],["full_distribution.json"])
        self.assertEqual(cfg["runtime_profile"],"gr00t_cpu")
        with self.assertRaises(ValueError):
            resolve("full_action_distribution","train",gpu_index=0)
    def test_gpu_explicit_and_no_cpu_gpu_mix(self):
        self.assertEqual(resolve("cuda_autograd",gpu_index=1)["gpu_index"],1)
        for name,kwargs in [("cuda_autograd",{}),("cpu_autograd",{"gpu_index":1}),("unknown",{})]:
            with self.assertRaises(ValueError):
                resolve(name,**kwargs)
    def test_catalog_copy(self):
        rows=list_recipes()
        rows[0]["artifacts"].clear()
        self.assertTrue(list_recipes()[0]["artifacts"])
        self.assertEqual(len(rows),len(RECIPES))
        self.assertIn("stage_motion_space", {row["id"] for row in rows})

def test_fixed_scan_recipe_and_preview_rejects_any_other_source_or_data(monkeypatch,tmp_path):
    from workbench.mcp import control_scan_gate as g, isolated_tests as it
    import pytest
    from unittest.mock import patch
    monkeypatch.setattr(g,"ROOT",tmp_path)
    (tmp_path/"outputs/b1k2026_control_scope").mkdir(parents=True)
    monkeypatch.setattr(g,"registry_bytes",lambda:b"{}")
    monkeypatch.setattr(g,"remote_manifest_identity",lambda:g.DATA_SHA256)
    cfg=resolve(g.RECIPE)
    assert cfg["script"]==g.ENTRY and cfg["script_args"]==g.ARGS
    assert cfg["runtime_profile"]=="a100_repo_cpu"
    assert next(x for x in list_recipes() if x["id"]==g.RECIPE)["parameters"]==[]
    for opts in ({"data_split":"validation"},{"gpu_index":0}):
        with pytest.raises(ValueError):
            resolve(g.RECIPE,**opts)
    kw=dict(runtime_profile=cfg["runtime_profile"],script=cfg["script"],args=cfg["script_args"],
        artifacts=cfg["artifacts"],timeout_seconds=cfg["timeout_seconds"],background=True,data_id=cfg["data_id"])
    with patch("workbench.mcp.remote_execution.identity",return_value="remote"):
        plan=it.preview(g.BRANCH,g.COMMIT,None,**kw)["plan"]
        assert plan["data_input"]["manifest_sha256"]==g.DATA_SHA256
        assert plan["data_input"]["registry_sha256"]==g.REGISTRY_SHA256
        assert plan["data_input"]["source_checkpoint_sha256"]==g.CHECKPOINT_SHA256
        assert "gpu_input" not in plan
        for modified in (dict(kw,script="tests/engineering/risky.py"),dict(kw,args=["--output","bad"]),
                         dict(kw,gpu_index=0),dict(kw,background=False)):
            with pytest.raises(ValueError):
                it.preview(g.BRANCH,g.COMMIT,None,**modified)
        with pytest.raises(ValueError):
            it.preview("main",g.COMMIT,None,**kw)
        monkeypatch.setattr(g,"remote_manifest_identity",lambda:"0"*64)
        with pytest.raises(ValueError,match="manifest"):
            it.preview(g.BRANCH,g.COMMIT,None,**kw)


def test_fixed_scan_mounts_and_atomic_publish_are_exact(monkeypatch,tmp_path):
    from workbench.mcp import control_scan_gate as g
    import json
    import pytest
    root=tmp_path/"qnext"; videos=tmp_path/"raw"
    root.mkdir(); videos.mkdir()
    manifest={"benchmark":"b1k2026","schema":"native-v3-split-v1","views":{}}
    reg={"episodes":[]}
    source=videos/"source_dataset/videos/test.mp4";source.parent.mkdir(parents=True);source.write_bytes(b"image")
    records=[]
    for split, (count, rows) in g.SPLITS.items():
        p=root/split
        for name in ("data","meta","videos"):
            (p/name).mkdir(parents=True)
        (p/"videos/test.mp4").symlink_to(source)
        ids=list(range(8000 if split=="train" else 8180,8180 if split=="train" else 8200))
        manifest["views"][split]={"path":str(p),"episodes":ids,"rows":rows,"tasks":[40],
            "videos":{"videos/test.mp4":str(source)}}
        for i in ids:
            reg["episodes"].append(dict(split=split,source_episode_id=i,occurrences=[
                dict(stage_id="door",occurrence_id="o",start=0,end=3)]))
            records.append(dict(split=split,source_episode_id=i,stage_id="door",occurrence_id="o",
                start=0,end_exclusive=3,gripper_timing={side:dict(observed_frames=3,adjacent_pairs=2,
                                            command=dict(polarity_switches=0),
                                            physical=dict(physical_oscillation_events=0))
                                                      for side in ("left","right")}))
    mp=root/"data_manifest.json";mp.write_text(json.dumps(manifest))
    rp=tmp_path/"registry.json";rp.write_text(json.dumps(reg))
    monkeypatch.setattr(g,"QNEXT",str(root));monkeypatch.setattr(g,"MANIFEST",str(mp))
    monkeypatch.setattr(g,"VIDEO_ROOT",str(videos));monkeypatch.setattr(g,"DATA_SHA256",g.digest(mp.read_bytes()))
    monkeypatch.setattr(g,"REGISTRY_SHA256",g.canonical_registry(rp.read_bytes()))
    monkeypatch.setattr(g,"registry_bytes",rp.read_bytes)
    identity={"manifest_sha256":g.DATA_SHA256,"registry_file_sha256":g.digest(rp.read_bytes())}
    mounts=g.a100_scan_mounts(identity,rp)
    assert "--bind" not in mounts and mounts.count("--ro-bind")==9
    assert str(source) in mounts and "/inputs/stage_registry.json" in mounts
    monkeypatch.setattr(g,"VIDEO_ROOT",str(videos/"source_dataset"))
    assert g.a100_scan_mounts(identity,rp)==mounts  # exact root/rel is allowed too
    monkeypatch.setattr(g,"VIDEO_ROOT",str(videos/"other_dataset"))
    with pytest.raises(ValueError):
        g.a100_scan_mounts(identity,rp)
    monkeypatch.setattr(g,"VIDEO_ROOT",str(videos))
    (root/"train/videos/test.mp4").unlink()
    with pytest.raises((ValueError,OSError)):
        g.a100_scan_mounts(identity,rp)
    r=dict(schema="physical23-candidate-scan-v1",task_id=40,source_episodes=200,
        manifest_sha256=g.DATA_SHA256,registry_sha256=g.REGISTRY_SHA256,
        scanner_sha256=g.SCANNER_SHA256,scope_sha256=g.SCOPE_SHA256,
        training_ready=False,execution_verified=False,records=records,
        gripper_timing=dict(schema="demonstration-gripper-timing-v1",threshold_detector_sha256=g.DETECTOR_SHA256,
           coverage={s:dict(episodes=n,total_frames=rows,annotated_frames=n*3,unannotated_frames=rows-n*3)
                     for s,(n,rows) in g.SPLITS.items()}))
    report=tmp_path/"outputs/b1k2026_control_scope";report.mkdir(parents=True)
    old=report/"task040-scan-v001.json";old.write_text("old")
    result=tmp_path/"result";result.mkdir()
    path=result/g.ARTIFACT;path.write_text(json.dumps(r))
    artifact=dict(status="ok",size=path.stat().st_size,sha256=g.digest(path.read_bytes()))
    verified=g.publish(tmp_path,result,artifact)
    assert (report/g.ARTIFACT).read_bytes()==path.read_bytes() and old.read_text()=="old"
    assert verified["report_sha256"]==g.digest(path.read_bytes())
    with pytest.raises(FileExistsError):
        g.publish(tmp_path,result,artifact)
    r["records"].pop();path.write_text(json.dumps(r))
    with pytest.raises(ValueError,match="occurrence coverage"):
        g.validate_report(path.read_bytes())

def test_fixed_scan_refuses_unknown_or_existing_prior_receipt(monkeypatch,tmp_path):
    from workbench.mcp import control_scan_gate as g, isolated_tests as it
    import pytest
    (tmp_path/"outputs/b1k2026_control_scope").mkdir(parents=True)
    g.assert_new_request(tmp_path,"first-request")
    it.write_receipt(tmp_path,dict(request_id="first-request",status="scheduled",
        plan=dict(data_input=dict(data_id=g.DATA_ID))))
    g.assert_new_request(tmp_path,"first-request")
    with pytest.raises(ValueError,match="previous fixed scan"):
        g.assert_new_request(tmp_path,"second-request")
    receipt=it.read_receipt(tmp_path,"first-request")
    assert receipt["status"]=="scheduled"
    (tmp_path/"outputs/b1k2026_control_scope"/g.ARTIFACT).write_text("existing")
    with pytest.raises(ValueError,match="already exists"):
        g.assert_new_request(tmp_path,"first-request")
    assert it.read_receipt(tmp_path,"first-request")==receipt
