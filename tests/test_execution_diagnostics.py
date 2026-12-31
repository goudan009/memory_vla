import math
import unittest
from unittest.mock import patch
from types import SimpleNamespace, ModuleType
from workbench.artifacts.failure_timeline import analyze, summarize
from workbench.artifacts.r1pro_control_pose import layout, NAMES

def row(t, *, cmd=0., yaw=0., x=0., truth=None, pairs=None, arm_cmd=0.):
    action=[0.]*23;action[0]=cmd;action[15]=arm_cmd
    s=dict(tick=t,q=[0.]*28,action=action,
        robot_pose=dict(position=[x,0,0],quaternion=[0,0,math.sin(yaw/2),math.cos(yaw/2)]),
        truth=truth or {})
    if pairs is not None:s["contacts"]=dict(available=True,pairs=pairs)
    return s

def events(out,kind):
    return [e for e in out["events"] if e["kind"]==kind]

class ExecutionTests(unittest.TestCase):
    def test_base_blockage_and_resume(self):
        rows=[row(t,cmd=.4,x=max(0,t-20)*.02) for t in range(1,40)]
        a=analyze(rows,steps=39,success=False,controls=layout())
        e=events(a,"base_motion_blocked")[0]
        self.assertEqual(e["evidence"]["mode"],"translation")
        self.assertTrue(e["recovered"])
        self.assertEqual(a["coverage"]["base_motion_blocked"],39)
        self.assertFalse(events(analyze(rows,steps=39,success=False),"base_motion_blocked"))
    def test_idle_and_sparse_gaps_not_blocked(self):
        for rows in ([row(t) for t in range(1,40)],[row(t,cmd=.5) for t in (1,20,40)]):
            a=analyze(rows,steps=40,success=False,controls=layout())
            self.assertFalse(events(a,"base_motion_blocked"))
    def test_ground_not_collision_and_external_contact_evidence(self):
        floor=dict(robot_link="/robot/base_link",other_link="/floor/collisionPlane",kind="ground")
        other=dict(robot_link="/robot/base_link",other_link="/cabinet/body",kind="external")
        rows=[row(t,cmd=.4,pairs=[floor,other]) for t in range(1,25)]
        a=analyze(rows,steps=24,success=False,controls=layout())
        e=events(a,"contact_associated_blockage")
        self.assertEqual(len(e),1)
        self.assertEqual(e[0]["confidence"],"candidate")
        self.assertEqual(e[0]["evidence"]["other_link"],"/cabinet/body")
        for s in rows:
            if s["tick"]%2==0:s["contacts"]["pairs"]=[floor]
        self.assertFalse(events(analyze(rows,steps=24,success=False,controls=layout()),"contact_associated_blockage"))
    def test_initial_state_not_operation_and_placement_recovery(self):
        rows=[row(t,truth=dict(open=t<10 or t>=40,inside=5<=t<20 or t>=50,held=False,toggled_on=False)) for t in range(1,115)]
        a=analyze(rows,steps=114,success=True)
        names=[m["kind"] for m in a["execution_milestones"]]
        self.assertEqual(names.count("initial_state"),4)
        self.assertIn("door_closed",names)
        self.assertIn("bag_left_microwave",names)
        e=events(a,"placement_lost")[0]
        self.assertEqual(e["operation_recovery"]["goal_observed_tick"],50)
        self.assertEqual(e["operation_recovery"]["status"],"recovered")
        result=summarize([dict(episode_key="ep",timeline=a)],total=1)
        self.assertEqual(result["operation_recovery"]["recovered"],1)
    def test_missing_recovery_evidence_not_failure(self):
        a=analyze([row(1,truth=dict(inside=True)),row(2,truth=dict(inside=False)),row(200)],steps=200,success=False)
        e=events(a,"placement_lost")[0]
        self.assertEqual(e["operation_recovery"]["status"],"unknown")
    def test_alternating_command_not_translation_blockage(self):
        rows=[row(t,cmd=.4*(-1)**t) for t in range(1,40)]
        a=analyze(rows,steps=39,success=False,base_reference=True)
        self.assertFalse(events(a,"base_motion_blocked"))
    def test_door_plateau_with_actual_grasp_and_later_recovery(self):
        rows=[]
        for t in range(1,105):
            angle=min(t,10)*.012 if t<70 else .9
            truth=dict(open=t>=70,inside=False,door_angle_rad=angle,
                       microwave_held_by_arm={"right":True})
            v=row(t,arm_cmd=.003*t,truth=truth)
            v["stage"]="task040_8f4e844fcf43"
            rows.append(v)
        out=analyze(rows,steps=104,success=True)
        e=events(out,"door_motion_stalled")[0]
        self.assertEqual(e["confidence"],"candidate")
        self.assertEqual(e["operation_recovery"]["status"],"recovered")
        self.assertEqual(e["operation_recovery"]["goal_observed_tick"],70)
    def test_failed_closure_requires_measured_grasp_interval(self):
        rows=[]
        for t in range(1,110):
            truth=dict(open=t<80,inside=True,door_angle_rad=.5 if t<80 else 0.,
                       microwave_held_by_arm={"right":t<20})
            s=row(t,truth=truth);s["stage"]="task040_ffd654eaff30";rows.append(s)
        out=analyze(rows,steps=109,success=True)
        e=events(out,"door_close_unfinished")[0]
        self.assertEqual(e["operation_recovery"]["goal_observed_tick"],80)
        self.assertEqual(e["operation_recovery"]["status"],"recovered")

    def test_native_contact_adapter_unknown_and_ground(self):
        from benchmarks.b1k2026.evaluation.spatial_truth import robot_contacts
        scene=object();robot=SimpleNamespace(scene=scene,link_prim_paths=["/robot/base_link"],
            floor_touching_base_link_names=["base_link"],
            links={"base_link":SimpleNamespace(prim_path="/robot/base_link")})
        og=ModuleType("omnigibson");og.sim=SimpleNamespace(scenes=[scene],floor_plane=SimpleNamespace(prim_path="/floor"))
        api=SimpleNamespace(get_contact_matrix_shape=lambda idx:(1,2),
            get_contact_row_indices=lambda idx,paths:SimpleNamespace(numel=lambda:1),
            get_contact_pairs=lambda idx,**kw:{("/robot/base_link","/floor/collisionPlane"),("/robot/base_link","/table/link")})
        usd=ModuleType("omnigibson.utils.usd_utils");usd.RigidContactAPI=api
        with patch.dict("sys.modules",{"omnigibson":og,"omnigibson.utils.usd_utils":usd}):
            out=robot_contacts(robot)
            self.assertTrue(out["available"])
            self.assertEqual({v["kind"] for v in out["pairs"]},{"ground","external"})
            api.get_contact_matrix_shape=lambda idx:None
            self.assertFalse(robot_contacts(robot)["available"])

    def test_native_contact_uses_registered_floor_links_without_floor_plane(self):
        from benchmarks.b1k2026.evaluation.spatial_truth import robot_contacts
        scene=SimpleNamespace(objects=[
            SimpleNamespace(category="floors",prim_path="/World/scene_0/floors_asset",
                            links={"base_link":SimpleNamespace(prim_path="/World/scene_0/floors_asset/base_link")}),
            SimpleNamespace(category="cabinet",prim_path="/World/scene_0/cabinet",
                            links={"body":SimpleNamespace(prim_path="/World/scene_0/cabinet/body")}),
        ])
        robot=SimpleNamespace(scene=scene,link_prim_paths=[
            "/robot/wheel_a","/robot/right_finger"],
            floor_touching_base_link_names=["wheel_a"],
            links={"wheel_a":SimpleNamespace(prim_path="/robot/wheel_a"),
                   "right_finger":SimpleNamespace(prim_path="/robot/right_finger")})
        og=ModuleType("omnigibson");og.sim=SimpleNamespace(scenes=[scene])
        api=SimpleNamespace(get_contact_matrix_shape=lambda idx:(2,2),
            get_contact_row_indices=lambda idx,paths:SimpleNamespace(numel=lambda:1),
            get_contact_pairs=lambda idx,**kw:{
                ("/World/scene_0/floors_asset/base_link","/robot/wheel_a"),
                ("/robot/wheel_a","/World/scene_0/cabinet/body"),
                ("/robot/right_finger","/World/scene_0/floors_asset/base_link"),
                ("/robot/wheel_a","/World/scene_0/floors_asset/base_link/visuals"),
            })
        usd=ModuleType("omnigibson.utils.usd_utils");usd.RigidContactAPI=api
        with patch.dict("sys.modules",{"omnigibson":og,"omnigibson.utils.usd_utils":usd}):
            out=robot_contacts(robot)
        by_pair={(r["robot_link"],r["other_link"]):r for r in out["pairs"]}
        self.assertEqual(by_pair[("/robot/wheel_a","/World/scene_0/floors_asset/base_link")]["kind"],"ground")
        self.assertEqual(by_pair[("/robot/wheel_a","/World/scene_0/floors_asset/base_link/visuals")]["kind"],"ground")
        self.assertEqual(by_pair[("/robot/wheel_a","/World/scene_0/cabinet/body")]["kind"],"external")
        self.assertEqual(by_pair[("/robot/right_finger","/World/scene_0/floors_asset/base_link")]["kind"],"external")
        self.assertEqual(by_pair[("/robot/wheel_a","/World/scene_0/cabinet/body")]["raw_pair"],
                         ["/robot/wheel_a","/World/scene_0/cabinet/body"])

    def test_native_contact_keeps_unknown_and_near_path_external(self):
        from benchmarks.b1k2026.evaluation.spatial_truth import robot_contacts
        scene=SimpleNamespace(objects=[SimpleNamespace(category="floors",prim_path="/floor",
            links={"base_link":SimpleNamespace(prim_path="/floor/base_link")})])
        robot=SimpleNamespace(scene=scene,link_prim_paths=["/robot/wheel"],
            floor_touching_base_link_names=["wheel"],
            links={"wheel":SimpleNamespace(prim_path="/robot/wheel")})
        og=ModuleType("omnigibson");og.sim=SimpleNamespace(scenes=[scene])
        api=SimpleNamespace(get_contact_matrix_shape=lambda idx:(1,1),
            get_contact_row_indices=lambda idx,paths:SimpleNamespace(numel=lambda:1),
            get_contact_pairs=lambda idx,**kw:{("/robot/wheel","/flooring/base_link"),
                                                ("/robot/wheel","/World/unknown")})
        usd=ModuleType("omnigibson.utils.usd_utils");usd.RigidContactAPI=api
        with patch.dict("sys.modules",{"omnigibson":og,"omnigibson.utils.usd_utils":usd}):
            out=robot_contacts(robot)
        self.assertEqual({r["kind"] for r in out["pairs"]},{"external"})
        self.assertTrue(all(r["raw_pair"] for r in out["pairs"]))

if __name__=="__main__":unittest.main()
