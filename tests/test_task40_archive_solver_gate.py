
"""Synthetic negative/positive controls for the one archived Task40 CPU recipe."""
import importlib.util
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

from workbench.artifacts import paired_door_trace_summary as saved
from workbench.mcp import paired_door_archive_gate as g, diagnostic_catalog, isolated_tests


def fixture(root):
    folder=root/"outputs/benchmarks/web"/saved.FIXED_JOB
    folder.mkdir(parents=True)
    trace=b"synthetic immutable stub; identity only\n"
    urdf=b"<robot name='synthetic'/>\n"
    names=g._sha(trace),g._sha(urdf)
    (folder/saved.TRACE).write_bytes(trace)
    (root/"synthetic.urdf").write_bytes(urdf)
    conf=dict(kind="b1k2026_stage_restore",mode=saved.MODE,max_actions=saved.STEPCOUNT,
              capture_job=saved.CAPTURE_JOB,episode=saved.EPISODE,seed=saved.SEED)
    (folder/"plan.json").write_text(json.dumps(dict(id=saved.FIXED_JOB,config=conf,stages=[dict(report="restore.json")])))
    (folder/"state.json").write_text(json.dumps(dict(status="complete",completed=1,total=1)))
    one=dict(start_q=[0.]*21,all_channel_peak=.23,all_channel_max_p95=.2,joint_peak=.1,
             joint_max_p95=.08,peak_position_m=.02,unknown_private_array=[1,2,3])
    d=dict(phase="complete",control_steps=saved.STEPCOUNT,actual_physics=True,
        pair=dict(pull_window=[197,395]),trace_sha256=names[0],snapshot_sha256=saved.SNAPSHOT_SHA,
        reference=dict(capture_job=saved.CAPTURE_JOB,measured_two_tcp_reference_sha256=saved.REFERENCE_SHA),
        results=dict(primary=one,alternate=one))
    raw=dict(protocol=saved.PROTOCOL,episode=saved.EPISODE,official_probe_mode=saved.MODE,passed=True,
             native_returncodes={saved.MODE:0},paired_door_diagnostic=d,
             source_sha256={"benchmarks/b1k2026/simulation/paired_door_speed.py":saved.PAIRED_CODE_SHA})
    (folder/"restore.json").write_text(json.dumps(raw))
    return folder,names


class ArchiveGate(unittest.TestCase):
    def test_registered_recipe_never_selects_data_or_gpu(self):
        cfg=diagnostic_catalog.resolve(g.RECIPE)
        self.assertEqual(cfg["runtime_profile"],"service")
        self.assertEqual(cfg["artifacts"],[g.ARTIFACT])
        row=next(x for x in diagnostic_catalog.list_recipes() if x["id"]==g.RECIPE)
        self.assertEqual(row["parameters"],[])
        for kw in (dict(gpu_index=0),dict(data_split="validation")):
            with self.assertRaises(ValueError):
                diagnostic_catalog.resolve(g.RECIPE,**kw)

    def test_caller_args_paths_other_scripts_gpus_and_output_aliases_fail(self):
        safe=dict(branch="main",commit="a"*40,tests=None,profile="service",entry=g.ENTRY,args=[],
                  artifacts=[g.ARTIFACT],seconds=g.TIMEOUT,background=True,split=None,gpu=None)
        for alternative in (dict(branch="other"),dict(entry="tests/engineering/other.py"),
                           dict(args=["other"]),dict(tests=["tests/test_other.py"]),dict(gpu=0),
                           dict(split="validation"),dict(background=False),dict(artifacts=["other.json"]),
                           dict(profile="gr00t_cpu"),dict(seconds=300)):
            with self.assertRaisesRegex(ValueError,"fixed archive recipe"):
                g.identity(**(safe|alternative))
        with self.assertRaisesRegex(ValueError,"fixed archive recipe"):
            isolated_tests.execution_plan("main","a"*40,None,"service",script="tests/engineering/other.py",
                artifacts=[g.ARTIFACT],timeout_seconds=g.TIMEOUT,background=True,data_id=g.DATA_ID)

    def test_fixed_descriptors_copy_only_validated_packets_and_source(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            folder,(trace,urdf)=fixture(root)
            with patch.multiple(saved,TRACE_SHA=trace,URDF_SHA=urdf,URDF=root/"synthetic.urdf"):
                packets=g._archive(root)
                self.assertEqual(set(packets),{"trace.jsonl","receipt.json","r1pro.urdf"})
                self.assertNotIn(b"unknown_private_array",packets["receipt.json"])
                route={"tests/engineering/gate_stub.py":b"synthetic approved code\n"}
                repo=root/"checkout"; scratch=root/"scratch";scratch.mkdir()
                for name,raw in route.items():
                    p=repo/name;p.parent.mkdir(parents=True);p.write_bytes(raw)
                with patch.object(g,"PINS",{n:g._sha(b) for n,b in route.items()}):
                    identity=g._identity(packets)
                    config=isolated_tests.execution_plan
                    with patch.object(g,"ROOT",root):
                        proposed=config("main","a"*40,None,"service",script=g.ENTRY,
                            artifacts=[g.ARTIFACT],timeout_seconds=g.TIMEOUT,background=True,data_id=g.DATA_ID)
                        self.assertEqual(proposed["data_input"],identity)
                    sandbox,binds=g.prepare(root,repo,scratch,identity)
                    self.assertEqual(len(binds),3)
                    self.assertIsNot(sandbox,repo)
                    self.assertTrue(all(path.stat().st_mode&0o777==0o400 for path,_ in binds))
                    self.assertTrue(all(str(target).startswith("/inputs/") for _,target in binds))
                    (repo/next(iter(route))).write_bytes(b"changed code")
                    with self.assertRaisesRegex(ValueError,"source identity"):
                        g.prepare(root,repo,scratch,identity)
                    (repo/next(iter(route))).write_bytes(next(iter(route.values())))
                    (folder/saved.TRACE).write_bytes(b"wrong trace")
                    with self.assertRaisesRegex(ValueError,"trace or URDF changed"):
                        g.prepare(root,repo,scratch,identity)

    def test_no_symlink_final_or_parent_and_no_incomplete_native_report(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            folder,(trace,urdf)=fixture(root)
            with patch.multiple(saved,TRACE_SHA=trace,URDF_SHA=urdf,URDF=root/"synthetic.urdf"):
                (folder/"state.json").write_text(json.dumps(dict(status="running",completed=0,total=1)))
                with self.assertRaisesRegex(ValueError,"did not complete"):
                    g._archive(root)
                tracefile=folder/saved.TRACE
                side=folder/"sibling"
                tracefile.replace(side)
                tracefile.symlink_to(side)
                with self.assertRaises(OSError):
                    g._read(tracefile,2048)
                parent=root/"redirect";parent.symlink_to(folder,target_is_directory=True)
                with self.assertRaises(OSError):
                    g._read(parent/"sibling",2048)

    def test_publish_whitelist_rejects_raw_array_unknown_key_and_forged_pass(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);p=folder/g.ARTIFACT
            datum=dict(state="coordinate_mismatch",expert_fk_mm=[16.,5.],expert_fk_rad=[.05,.05])
            p.write_text(json.dumps(datum))
            g.publish(folder,folder/"clean")
            accepted=json.loads((folder/"clean"/g.ARTIFACT).read_text())
            self.assertFalse(accepted["authorize_simulation_followup"])
            self.assertEqual(accepted["position_limit_mm"],15.)
            for bad in (datum|dict(q=[1,2,3]),datum|dict(expert_fk_mm=[1.,2.]),
                        dict(state="approved",rows=[1]),dict(state="numeric_screen_unavailable",message="private")):
                p.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    g.publish(folder,folder/"never")
            self.assertFalse((folder/"never").exists())

    def test_archived_source_bundle_files_match_exact_reviewed_hashes(self):
        root=Path(__file__).resolve().parents[1]
        for name,pin in g.PINS.items():
            self.assertEqual(g._sha(g._read(root/name,256*1024)),pin,name)


class ExactNumerics(unittest.TestCase):
    def test_scipy_model_coordinate_gate_stops_before_screen(self):
        import numpy as np
        from benchmarks.b1k2026.evaluation import recovery_controller
        from workbench.artifacts import paired_door_focus_core as core
        path=Path(__file__).resolve().parent/"engineering"/"task40_paired_door_archive_solver.py"
        spec=importlib.util.spec_from_file_location("archive_test_runner",path)
        run=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            raw=b"synthetic trigger, no recorded inputs"
            (root/"trace.jsonl").write_bytes(raw)
            one=dict(all_channel_peak=.1,all_channel_max_p95=.1,joint_peak=.1,joint_max_p95=.1,peak_position_m=0.)
            ticket=dict(job_id=saved.FIXED_JOB,urdf_sha256=saved.URDF_SHA,
                terminal=dict(trace_sha256=g._sha(raw),pair=dict(pull_window=[197,395]),
                results=dict(primary=one,alternate=one)))
            (root/"receipt.json").write_text(json.dumps(ticket))
            rows=[dict(q=[0.]*21,tcp=[[0.,0.,0.,0.,0.,0.,1.]]*2,base_velocity=[.1,0.,0.],
                       joint_velocity=[.1]*18,finger_targets=[0.,0.]) for _ in range(429)]
            groups={k:rows for k in ("expert","primary","alternate")}
            class Config:
                base_cap=tuple([1.]*3)
                velocity=tuple([1.]*18)
                def fk(self, q):
                    return np.array([[.016,0,0],[.004,0,0]]),np.array([np.eye(3)]*2)
            with patch.object(run,"Path",lambda s:root if s=="/inputs" else Path(s)), \
                 patch.object(saved,"TRACE_SHA",g._sha(raw)),patch.object(saved,"parse_bytes",return_value=groups), \
                 patch.object(recovery_controller,"R1Kinematics",return_value=Config()), \
                 patch.object(core,"run_verified",side_effect=AssertionError("no screen on failed coordinate gate")):
                val=run.run()
                self.assertEqual(val["state"],"coordinate_mismatch")
                self.assertEqual(val["expert_fk_mm"],[16.,4.])
