"""CPU-only method, identity, and differential-evidence tests."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.b1k2026.simulation import task40_load_mass as mass
from benchmarks.b1k2026.simulation import task40_load_readback as probe
from benchmarks.b1k2026.simulation import task40_load_operator as operator


def body(mult=1):
    return dict(prim_path="/World/bag",mass_kg=.135*mult,
        inertia_kg_m2_colmajor=[.002*mult,0,0,0,.002*mult,0,0,0,.004*mult],
        gravity_disabled=False,com_pose_body=[0.,0.,0.,0.,0.,0.,1.])


def pose(z=0.):
    return dict(position_m=[0.,0.,z],quaternion_xyzw=[0.,0.,0.,1.])


def grab():
    return dict(type="PhysicsFixedJoint",enabled=True,target_bag=True,body0="/World/robot/finger",
                body1="/World/bag",local_pos0=[0.,0.,0.],local_pos1=[0.,0.,0.],
                local_rot0=[0.,0.,0.,1.],local_rot1=[0.,0.,0.,1.])


def trial(scale=1.,z=.8):
    return dict(arm="right",pair=1,scale=scale,source_identity={"src":"example"},runtime_scene={"ccd":False},
        start_base=pose(),start_bag=pose(.8),start_q=[0]*28,start_dq=[0]*28,anchor=grab(),
        drive_slots=[3,4],body_initial=body(),body_effective=body(scale),gravity=[0.,0.,-9.81],
        hold=[dict(tick=t,tcp_world={"right":pose(z)},stationary=True,held=True,external_bag_support=False,
                   actual_q=[0.9]*28,
                   drive=dict(position_targets=[1.]*28,measured_projected_effort=[2.]*28)) for t in range(554,584)])


class MassTests(unittest.TestCase):
    def test_mass_change_scales_full_tensor_preserves_com(self):
        for scale in probe.SCALES:
            with self.subTest(scale=scale):
                self.assertTrue(mass.mass_verified(body(),body(scale),scale))
                altered=body(scale)
                altered["com_pose_body"][0]=.02
                self.assertFalse(mass.mass_verified(body(),altered,scale))
                altered=body(scale); altered["inertia_kg_m2_colmajor"][3]=.02
                self.assertFalse(mass.mass_verified(body(),altered,scale))
                altered=body(scale); altered["gravity_disabled"]=True
                self.assertFalse(mass.mass_verified(body(),altered,scale))

    def test_one_times_never_calls_a_setter(self):
        with patch.object(mass,"rigid_packet",return_value=body()) as p:
            sim=SimpleNamespace()
            self.assertEqual(mass.apply_runtime_mass(sim,object(),body(),1.0),(body(),body()))
            self.assertEqual(p.call_count,2)
        for scale in (True,0.,2.,float("nan")):
            with self.assertRaisesRegex(ValueError,"unregistered"):
                mass.apply_runtime_mass(None,None,body(),scale)

    def test_authoritative_assisted_body_selects_only_native_gravity_chain(self):
        def member(path,*,gravity=True,disabled=False,kind="RigidDynamicPrim"):
            return dict(body(),prim_path=path,gravity_disabled=not gravity,
                        simulation_disabled=disabled,native_link_type=kind)
        members={"/top":member("/top"),"/root":member("/root"),"/label":member("/label",gravity=False),
                 "/unlinked":member("/unlinked")}
        anchor=dict(grab(),body1="/top",prim="/hand/ag_constraint")
        edges=[("/root","/top"),("/top","/label")]
        expected=dict(prim=anchor["prim"],body0="/hand",body1="/top")
        good=mass.select_gravity_load(members,edges,[expected],anchor)
        self.assertTrue(good["mass_intervention_eligible"])
        self.assertEqual(good["attached_path"],"/top")
        self.assertEqual(good["load_paths"],["/root","/top"])
        self.assertEqual(good["excluded_paths"],["/label","/unlinked"])
        anchored=dict(prim="/fixture/fixed",body0=None,body1="/root")
        self.assertFalse(mass.select_gravity_load(members,edges,[expected,anchored],anchor)["mass_intervention_eligible"])
        members["/root"]["simulation_disabled"]=None
        self.assertFalse(mass.select_gravity_load(members,edges,[expected],anchor)["mass_intervention_eligible"])
        members["/root"]=member("/root",gravity=False)
        members["/top"]=member("/top",gravity=False)
        self.assertEqual(mass.select_gravity_load(members,edges,[expected],anchor)["load_paths"],[])
        self.assertFalse(mass.select_gravity_load(members,edges,[expected],anchor)["mass_intervention_eligible"])

    def test_all_component_mass_changes_and_no_changed_body_coverage(self):
        before={a:dict(body(),prim_path=a) for a in ("/root","/top")}
        after={a:dict(body(1.5),prim_path=a) for a in before}
        self.assertTrue(mass.mass_component_verified(before,after,1.5))
        after["/top"]=dict(body(),prim_path="/top")
        self.assertFalse(mass.mass_component_verified(before,after,1.5))
        after.pop("/top")
        self.assertFalse(mass.mass_component_verified(before,after,1.5))

    def test_positive_receipt_is_mandatory_and_restricted(self):
        self.assertEqual(operator.request_ok(1)["phase"],"readback_only")
        self.assertEqual(operator.request_ok(1,0.5,2,"20261220-195216-a834b2ad","a"*64)["phase"],"mass_only")
        for args in ((.5,2,None,None),(1.01,2,"20261220-195216-a834b2ad","a"*64),
                     (.5,4,"20261220-195216-a834b2ad","a"*64),(.5,1,"../../foo","a"*64),
                     (True,1,"20261220-195216-a834b2ad","a"*64),(.5,1,"20261220-195216-a834b2ad","b"*63)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                operator.request_ok(1,*args)
        self.assertTrue(probe.certificate_allowed(probe.FRESH_CERT,"b"*64))
        self.assertFalse(probe.certificate_allowed("20261220-195216-a834b2ae","b"*64))

    def test_signed_differential_same_command(self):
        reference=trial(1.0,0.8)
        high=mass.paired_trials(reference,trial(1.5,0.798))
        low=mass.paired_trials(reference,trial(0.5,0.803))
        self.assertTrue(high["usable"] and low["usable"])
        self.assertAlmostEqual(high["p50_relative_droop_mm"],2.)
        self.assertAlmostEqual(low["p50_relative_droop_mm"],-3.)
        self.assertEqual(high["paired_ticks"],30)
        self.assertIsNone(high["world_target"])

    def test_missing_grip_support_drive_or_coverage_cannot_score(self):
        for mutator in (
            lambda x:x["anchor"].update(body1="/World/different"),
            lambda x:x["hold"][10].update(external_bag_support=None),
            lambda x:x["hold"][0].update(external_bag_support=True),
            lambda x:x["hold"][-1].update(held=False),
            lambda x:x["hold"][10].update(stationary=False),
            lambda x:x["hold"][10]["drive"]["position_targets"].__setitem__(3,1.01),
            lambda x:x["hold"].pop(15), lambda x:x["start_q"].__setitem__(10,.02),
            lambda x:x["runtime_scene"].update(ccd=True), lambda x:x.update(pair=2)):
            x=copy.deepcopy(trial(1.5,.798))
            mutator(x)
            self.assertFalse(mass.paired_trials(trial(),x)["usable"])

if __name__=="__main__":
    unittest.main()
