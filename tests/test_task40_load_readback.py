"""CPU-only controls for the dedicated Task40 load readback candidate."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager

import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("task40_load_unit",ROOT/"benchmarks/b1k2026/simulation/task40_load_readback.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def cfg():
    return dict(kind=m.KIND,mode=m.MODE,gpu=1,notes="single native channel readback",
                episode=8180,seed=42,max_steps=600,phase="readback_only")


class ContractTests(unittest.TestCase):
    def test_scope_changes(self):
        for change in ({"phase":"paired_mass"},{"max_steps":601},{"gpu":2},{"gpu":True},
                       {"episode":8191},{"seed":0},{"mass":.5},
                       {"mode":"official_stage_failure_trace"}):
            with self.subTest(change=change):
                self.assertEqual(m.spec_request(cfg())["episode"],8180)
                with self.assertRaises(ValueError):
                    m.spec_request(dict(cfg(),**change))

    def test_sharing_is_gpu1_explicit_single_idle_blender_only(self):
        cfg_share=dict(cfg(),allow_idle_blender=True)
        self.assertTrue(m.spec_request(cfg_share)["allow_idle_blender"])
        for bad in (dict(cfg_share,gpu=0),dict(cfg_share,allow_idle_blender=1),
                    dict(cfg_share,allow_idle_blender=False)):
            with self.assertRaises(ValueError):
                m.spec_request(bad)
        ready=dict(index=1,allowed=True,processes=[(123,"/usr/bin/blender")], utilization=0,
                   used_mib=2473,free_mib=46014,owner=lambda pid,n:pid==123 and n.endswith("/blender"))
        self.assertTrue(m.can_share_blender(**ready))
        for change in ({"index":0},{"allowed":False},{"utilization":11},{"used_mib":40960},
                       {"free_mib":15999},{"processes":[(1,"python")]},{"owner":lambda *_:False},
                       {"processes":[]},{"processes":[(123,"/usr/bin/blender"),(124,"python")]}):
            with self.subTest(change=change):
                self.assertFalse(m.can_share_blender(**dict(ready,**change)))

    def test_only_authorized_A3_mass_has_memory_based_concurrency(self):
        raw=dict(cfg(),phase="mass_only",max_steps=m.MASS_MAX_STEPS,mass_scale=.5,pair=1,
                 positive_job="20261220-210000-abcd0000",positive_sha256="b"*64,allow_a3_concurrency=True)
        self.assertTrue(m.spec_request(raw)["allow_a3_concurrency"])
        with self.assertRaises(ValueError):m.spec_request(dict(cfg(),allow_a3_concurrency=True))
        with self.assertRaises(ValueError):m.spec_request(dict(raw,allow_a3_concurrency=False))
        self.assertTrue(m.shared_capacity_ok(used_mib=2473,free_mib=46014))
        self.assertTrue(m.shared_capacity_ok(used_mib=18000,free_mib=31000))
        self.assertFalse(m.shared_capacity_ok(used_mib=26000,free_mib=22100))
        self.assertFalse(m.shared_capacity_ok(used_mib=12000,free_mib=15999))

    def test_exact_old_positive_requires_same_physical_AST_and_dependencies(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        with TemporaryDirectory() as d:
            base=Path(d)
            old=base/"positive"/"isolated-source"
            new=base/"new"
            worker="import ast\ndef worker():\n    return 69\ndef gpu_identity():\n    return True\n"
            for root in (old,new):
                w=root/m.SOURCE
                w.parent.mkdir(parents=True)
                w.write_text(worker)
                (w.parent/"task40_load_mass.py").write_text("x=1")
                for i in range(41):(w.parent/f"a{i}.py").write_text("x=1")
            info=dict(m.LEGACY_POSITIVE_IDENTITY,checkout_source_sha256=m.sha(old/m.SOURCE))
            with patch.object(m,"LEGACY_POSITIVE_IDENTITY",info):
                (new/m.SOURCE).write_text(worker.replace("return True","return False"))
                self.assertTrue(m.legacy_science_compatible(old.parent,info,new))
                self.assertFalse(m.legacy_science_compatible(old.parent,dict(info,execution_commit="x"),new))
                (new/m.SOURCE).write_text(worker.replace("return 69","return 70"))
                self.assertFalse(m.legacy_science_compatible(old.parent,info,new))
                (new/m.SOURCE).write_text(worker+"\ndef main():\n    return 123\n")
                self.assertFalse(m.legacy_science_compatible(old.parent,info,new))
                (new/m.SOURCE).write_text(worker)
                (new/(Path(m.SOURCE).parent/"task40_load_mass.py")).write_text("x=2")
                self.assertFalse(m.legacy_science_compatible(old.parent,info,new))

    def test_preview_digest_covers_scientific_and_execution_identity(self):
        request=cfg(); v="a"*64
        frozen=dict(request,certificate=m.CERT,certificate_sha256=m.CERT_SHA,snapshot_sha256=v,action_sha256=v,
                    raw_sha256=v,checkout_source_sha256=v,readonly_project="/data",behavior_root="/og",python="/python",
                    gpu_uuid="GPU-345",behavior_file_sha256={f"/og/{i}":v for i in range(len(m.BEHAVIOR_RUNTIME_PINS))},
                    asset_file_sha256={f"/assets/{i}":v for i in range(3)},
                    identity=dict(behavior_revision=m.BEHAVIOR_SHA,omnigibson_version="3.9.3-post2",
                                  asset_revision=v,scene_sha256=v,controller_sha256=v,registry_sha256=v))
        digest=m.preview_binding(request,frozen)
        for key in ("snapshot_sha256","action_sha256","raw_sha256","checkout_source_sha256"):
            other=dict(frozen,**{key:"b"*64})
            self.assertNotEqual(m.preview_binding(request,other),digest)
        for key in ("behavior_file_sha256","asset_file_sha256","identity"):
            other=copy.deepcopy(frozen)
            k=next(iter(other[key])) if key!="identity" else "controller_sha256"
            other[key][k]="b"*64
            self.assertNotEqual(m.preview_binding(request,other),digest)
        self.assertNotEqual(m.preview_binding(request,dict(frozen,gpu_uuid="GPU-ab")),digest)
        with self.assertRaises(ValueError):
            m.preview_binding(request,dict(frozen,force=True))

    def test_early_native_api_guard_and_module_ownership(self):
        from unittest.mock import patch
        from types import ModuleType
        def symbols(name, methods):
            return type(name,(),{key:lambda:None for key in methods})
        controllers=ModuleType("omnigibson.controllers")
        controllers.ControllerView=symbols("ControllerView",("get_control_type","get_isaac_kp",
            "get_isaac_kd","get_use_delta_commands","reverse_preprocess_command"))
        controllers.ControlType=type("ControlType",(),dict(POSITION=0,VELOCITY=1,EFFORT=2))
        constants=ModuleType("omnigibson.utils.constants")
        constants.JointType=type("JointType",(),dict(JOINT_PRISMATIC="prismatic",JOINT_REVOLUTE="revolute"))
        robot=ModuleType("omnigibson.robots.robot")
        robot.Robot=symbols("Robot",("get_joint_position_targets","get_joint_velocity_targets",
            "get_joint_efforts","get_joint_positions","get_joint_velocities","get_eef_pose"))
        views=ModuleType("omnigibson.utils.usd_utils")
        class View:
            @classmethod
            def flush_control(cls):
                return None
        views.ControllableObjectViewAPI=View
        with patch.dict("sys.modules",{x.__name__:x for x in (controllers,constants,robot,views)}):
            self.assertNotIn("ControlType",vars(constants))
            m.native_api_preflight()
            del robot.Robot.get_joint_efforts
            with self.assertRaisesRegex(ValueError,"missing pinned runtime method: Robot.get_joint_efforts"):
                m.native_api_preflight()

    def test_native_height_and_finite_inputs(self):
        self.assertAlmostEqual(m.height([0.,0.,1.],[0.,0.,-9.81]),1.)
        self.assertAlmostEqual(m.height([0.,1.,0.],[0.,-10.,0.]),1.)
        with self.assertRaises(ValueError):
            m.vec([0.,float("nan"),0.],3,"bad")
        with self.assertRaises(ValueError):
            m.vec([False,0.,0.],3,"bad")
        with self.assertRaises(ValueError):
            m.height([0.,0.,1.],[0.,0.,0.])


class Rig:
    def __init__(self, *, no_grasp=False, slip=False, silent=False, moving=False, false_grasp=False,
                 wrong_final_write=False, early_termination=False, anchor_swap=False):
        self.i=0
        self.flushed=[]
        self.no_grasp=no_grasp
        self.slip=slip
        self.silent=silent
        self.moving=moving
        self.false_grasp=false_grasp
        self.wrong_final_write=wrong_final_write
        self.early_termination=early_termination
        self.anchor_swap=anchor_swap
        self.metadata=dict(names=["base_footprint_x_joint","base_footprint_y_joint",
                               "base_footprint_rz_joint"]+["q"+str(i) for i in range(25)],
            positions=list(range(3,25)),velocities=[0,1,2],hold_positions=list(range(3,21)),
            gravity_world_m_s2=[0.,0.,-9.81])
        self.robot=SimpleNamespace(get_joint_position_targets=lambda **kw:[1.]*28,
            get_joint_velocity_targets=lambda **kw:[0.]*28,
            get_joint_efforts=lambda **kw:[2.]*28,
            get_eef_pose=lambda arm:([1.,1.,1.],[0.,0.,0.,1.]),
            get_position_orientation=lambda:([0.,0.,0.],[0.,0.,0.,1.]))
        self.sim=SimpleNamespace(stage=object())
        self.captured=[]
        self.phase=[]

    @contextmanager
    def monitor(self,*unused):
        assert not self.flushed
        yield self.flushed

    def step(self,action):
        self.i+=1
        self.phase.append(action)
        if not self.silent:
            for _ in range(4):
                self.flushed.append(dict(dof_position_targets=[1.]*28,
                                         dof_velocity_targets=[0.]*28))
            if self.wrong_final_write:
                self.flushed[-1]["dof_position_targets"][3]=3.
        return None,None,[self.early_termination],[False],None

    def physical(self,t):
        held=t>=446 and not self.no_grasp and not (self.slip and t>=500)
        return dict(truth=dict(held=held,on_bar=not held,grasp_unknown=False),
                    object_poses=dict(bag=dict(position=[0.,1.,.5],quaternion=[0.,0.,0.,1.])),
                    joint_positions=[1.]*28,
                    joint_velocities=[1. if self.moving else 0.]*28)

    def constraints(self,*unused):
        return {"left":None,"right":dict(enabled=True,target_bag=True,type="PhysicsFixedJoint",local_pos0=(.3 if self.anchor_swap and self.i>=500 else .2,0.,0.))} if (
            self.physical(self.i)["truth"]["held"] and not self.false_grasp) else {"left":None,"right":None}

    def run(self):
        actions=[[i*.001]*23 for i in range(m.STOP)]
        return m.execute_trace(env=self,robot=self.robot,bag=object(),sim=self.sim,actions=actions,
            metadata=self.metadata,capture=lambda row:self.captured.append(dict(row)),monitor=self.monitor,
            physical=self.physical,make_hold=lambda *_:[-.5]*23,contacts=lambda _:{"available":False},
            constraints=self.constraints)


class NativeCpuTests(unittest.TestCase):
    def test_full_audited_replay_stops_at_583_and_keeps_no_target_unknown(self):
        r=Rig()
        a=r.run()
        assert r.i==a["recorded_steps"]==583 and a["first_physical_hold_tick"]==446
        self.assertAlmostEqual(r.phase[0][0],1.377)
        self.assertAlmostEqual(r.phase[462][0],1.839)
        assert r.phase[463][0]==-.5 and r.captured[-1]["source_state_frame"] is None
        assert r.captured[462]["source_state_frame"]==1840
        assert [v["tick"] for v in r.captured]==list(range(1,584))
        assert a["final_quiet_window"]==[554,583] and r.captured[-1]["stationary"] is True
        assert r.captured[-1]["drive"]["cartesian_target_world_m"] is None
        assert a["quiet_eef_height_m"]=={"left":1.,"right":1.}
        assert not a["contact_available_ticks"] and a["gravity_causality_supported"] is None



    def test_mass_mode_replays_exact_source_suffix_after_unchanged_hold(self):
        r=Rig()
        source=[[i*.001]*23 for i in range(m.MASS_END)]
        entered=[]
        ro=[]
        def physical(tick):
            row=r.physical(tick)
            if tick>=630:
                row["truth"].update(held=False,on_bar=False,inside=tick<640)
            return row
        result=m.execute_trace(env=r,robot=r.robot,bag=object(),sim=r.sim,actions=source,
            metadata=r.metadata,capture=ro.append,monitor=r.monitor,physical=physical,
            make_hold=lambda *_:[-.5]*23,contacts=lambda _:{"available":False},constraints=r.constraints,
            bag_support=lambda:False,before_stationary_hold=lambda row,arm:entered.append((row["tick"],arm)),
            post_hold=True)
        self.assertEqual(entered,[(463,"right")])
        self.assertEqual(result["recorded_steps"],1353)
        self.assertEqual(result["first_carry_release_tick"],630)
        self.assertEqual(result["first_post_release_not_inside_tick"],640)
        self.assertEqual(result["final_quiet_window"],[554,583])
        self.assertEqual(result["qualified_stationary_unsupported_ticks"],30)
        self.assertEqual(ro[583]["source_state_frame"],1841)
        self.assertEqual(ro[-1]["source_state_frame"],2610)
        self.assertEqual(r.phase[-1],source[2609])

    def test_independent_full_second_keeps_inconsistent_raw_velocity(self):
        r=Rig(moving=True)
        rows=[]
        summary=m.execute_verified_trace(env=r,robot=r.robot,bag=object(),sim=r.sim,
            actions=[[i*.001]*23 for i in range(m.STOP)],metadata=r.metadata,capture=rows.append,
            monitor=r.monitor,physical=r.physical,make_hold=lambda *_:[-.5]*23,
            contacts=lambda _:{"available":True},constraints=r.constraints,bag_support=lambda:False)
        a=summary["position_static_audit"]
        self.assertEqual((len(rows),a["uncounted_anchor_tick"],a["window_ticks"],a["qualified_ticks"]),
                         (583,553,[554,583],30))
        self.assertEqual(a["raw_velocity_quiet_ticks"],0)
        self.assertEqual(len(a["velocity_disagreement_dof_indices"]),21)
        self.assertEqual(rows[-1]["actual_dq"],[1.]*28)
        self.assertIs(rows[-1]["stationary"],False)
        self.assertEqual(summary["original_velocity_gate_error"],m.QUIET_ERROR)
        for mutate in (lambda s:s["actual_q"].__setitem__(3,1.01),
                       lambda s:s["tcp_world"]["right"]["position_m"].__setitem__(2,.995),
                       lambda s:s.__setitem__("external_bag_support",None),
                       lambda s:s["drive"].__setitem__("arm_trunk_base_readback_agrees",False),
                       lambda s:s["live_grasp"].__setitem__("right",None)):
            other=copy.deepcopy(rows)
            mutate(other[552]) # rejects violation on the first of 30 differences too
            with self.assertRaises(ValueError):m.position_static_summary(other,r.metadata,False)
        with self.assertRaisesRegex(ValueError,"incomplete native trace"):
            m.position_static_summary(rows[:-1],r.metadata,False)

    def test_saved_observation_keeps_original_terminal_receipt(self):
        from tempfile import TemporaryDirectory
        r=Rig(moving=True)
        with self.assertRaisesRegex(ValueError,"no verified"):
            r.run()
        for row in r.captured:
            row["external_bag_support"]=False
            row["contact"]["available"]=True
        with TemporaryDirectory() as tmp:
            trace=Path(tmp)/"rows.jsonl"
            trace.write_bytes(b"".join(m.blob(row)+b"\n" for row in r.captured))
            original=dict(phase="readback_only",mass_scale=1.,control_hz=30,physics_hz=120,
                mass_changed=False,model_invoked=False,bag_body_at_hold_end=[{}],
                intervention={"previous_tick":463},drive_layout=r.metadata,passed=False,error={"type":"ValueError","message":m.QUIET_ERROR})
            result=m.verify_saved_hold(original,{"status":"failed"},trace)
            self.assertFalse(result["passed"])
            self.assertEqual(result["original_terminal_status"],"failed")
            self.assertEqual(result["position_static_audit"]["qualified_ticks"],30)
            self.assertNotIn("position_static_audit",original)
            with self.assertRaises(ValueError):
                m.verify_saved_hold(dict(original,error={"type":"ValueError","message":"slipped"}),
                                    {"status":"failed"},trace)

    def test_gripper_and_core_disagreements_preserve_both_actual_readings(self):
        r=Rig()
        def read(index):
            last=dict(dof_position_targets=[1.]*28,dof_velocity_targets=[0.]*28)
            last["dof_position_targets"][index]=1.25
            return m.read_drives(r.robot,[last]*4,r.metadata)
        finger=read(23)
        self.assertTrue(finger["arm_trunk_base_readback_agrees"])
        self.assertEqual(finger["position_targets"][23],1.25)
        self.assertEqual(finger["step_end_position_readback"][23],1.)
        self.assertEqual(finger["position_readback_delta_by_dof"],{"23":-.25})
        arm=read(3)
        self.assertFalse(arm["arm_trunk_base_readback_agrees"])
        self.assertEqual(arm["position_readback_delta_by_dof"],{"3":-.25})
        self.assertIsNone(arm["cartesian_target_world_m"])

    def test_failures_fail_closed(self):
        for change,reason in [
            ({"no_grasp":True}, "did not establish"),
            ({"slip":True}, "slipped"),
            ({"silent":True}, "native physics substeps"),
            ({"wrong_final_write":True}, "no verified final"),
            ({"false_grasp":True}, "predicate lacks"),
            ({"moving":True}, "no verified final"),
            ({"early_termination":True},"terminated"),
            ({"anchor_swap":True},"anchors changed"),
        ]:
            with self.subTest(change=change):
                r=Rig(**change)
                with self.assertRaisesRegex(ValueError,reason):
                    r.run()
                self.assertLessEqual(r.i,583)

if __name__=="__main__":
    unittest.main(verbosity=2)
