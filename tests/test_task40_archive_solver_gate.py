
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
            components={k:dict(peak=5.,p95=4.) for k in g._COMPONENTS}
            def window(a,b):
                return dict(samples=b-a,orientation_before_peak_rad=[3.,3.],
                    orientation_after_peak_rad=[.05,.05],components_mm=components,
                    common_rotation_lower_bound_rad=dict(p95=.02,peak=.04,peak_tick=a),
                    hands={h:dict(peak_tick=a,peak_mm=z,components_at_peak_mm={k:2. for k in g._COMPONENTS})
                           for h,z in (("left",16.),("right",5.))})
            scopes={k:window(*d) for k,d in g._FRAME_SCOPES.items()}
            datum=dict(state="coordinate_mismatch",expert_fk_mm=[16.,5.],expert_fk_rad=[.05,.05],
                       eef_transform_usd_sha256=g._EEF_USD_SHA,
                       frame_diagnostics={k:scopes for k in g._FRAME_PHASES})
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
                 patch.object(run,"_verified_eef_topology",return_value=np.diag([-1.,1.,-1.])), \
                 patch.object(saved,"TRACE_SHA",g._sha(raw)),patch.object(saved,"parse_bytes",return_value=groups), \
                 patch.object(recovery_controller,"R1Kinematics",return_value=Config()), \
                 patch.object(core,"run_verified",side_effect=AssertionError("no screen on failed coordinate gate")):
                val=run.run()
                self.assertEqual(val["state"],"coordinate_mismatch")
                self.assertEqual(val["expert_fk_mm"],[16.,4.])
                self.assertEqual(val["expert_fk_rad"],[np.pi,np.pi])
                full=val["frame_diagnostics"]["expert"]["full"]
                self.assertEqual(full["orientation_before_peak_rad"],[0.,0.])
                self.assertAlmostEqual(full["common_rotation_lower_bound_rad"]["peak"],0.)
                self.assertAlmostEqual(full["components_mm"]["common"]["peak"],10.)
                self.assertAlmostEqual(full["components_mm"]["horizontal_common"]["p95"],10.)
                self.assertAlmostEqual(full["components_mm"]["differential"]["peak"],6.)
                self.assertAlmostEqual(full["components_mm"]["separation_lower_bound"]["p95"],6.)
                self.assertEqual(val["frame_diagnostics"]["alternate"]["pull"]["samples"],198)

    def test_reviewed_eef_edges_require_both_sides_and_exact_provenance(self):
        import numpy as np
        path=Path(__file__).resolve().parent/"engineering"/"task40_paired_door_archive_solver.py"
        spec=importlib.util.spec_from_file_location("archive_test_frame",path)
        run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            geometry=root/run.EEF_TOPOLOGY;geometry.parent.mkdir(parents=True)
            def edge(side):
                return dict(child=side+"_eef_link",parent=side+"_gripper_link",type="PhysicsFixedJoint",
                            pos0=[0,0,-.06],pos1=[0,0,0],quat0_xyzw=[0,1,0,0],quat1_xyzw=[0,0,0,1])
            datum=dict(provenance=dict(sha256=run.EEF_USD_SHA),joints=[edge("left"),edge("right")])
            with patch.object(run,"Path",lambda s:root if s=="/source" else Path(s)):
                geometry.write_text(json.dumps(datum))
                rot=run._verified_eef_topology()
                np.testing.assert_allclose(rot,np.diag([-1.,1.,-1.]),atol=1e-12)
                ref=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
                xyz=np.zeros((2,3));J=np.zeros((12,21))
                class Body:
                    base_cap=np.ones(3);velocity=np.ones(18);lower=-np.ones(18);upper=np.ones(18)
                    def fk(self,q):return xyz,np.array([ref,ref]),J
                pos,ori,Jout=run._ArchiveEefView(Body(),rot).fk(np.zeros(21))
                self.assertIs(pos,xyz);self.assertIs(Jout,J)
                np.testing.assert_allclose(ori,np.array([ref@rot,ref@rot]),atol=1e-12)
                self.assertFalse(np.allclose(ori[0],rot@ref))
                for invalid in (datum|dict(joints=[edge("right")]),
                                datum|dict(joints=[edge("left"),edge("right")|dict(pos0=[0,0,-.061])]),
                                datum|dict(provenance=dict(sha256="other"))):
                    geometry.write_text(json.dumps(invalid))
                    with self.assertRaises(ValueError):
                        run._verified_eef_topology()
