"""The v2 contract at raw USD, sealed-report, native geometry and live solver boundaries."""
from time import perf_counter
from types import SimpleNamespace as NS
import numpy as np
import pytest

from benchmarks.b1k2026.evaluation import task40_contact_spec as spec, spatial_truth
from workbench.artifacts import task40_collision as rules
from test_task40_collision_report import SCENE, OVEN, FINGER, ARM, TARGETS, pair, sensor, flow
from test_task40_wb_avoidance import wb, command, next_q, model


@pytest.mark.parametrize("link", ["base_link","right_arm_link2","zed_link","torso_link2","left_gripper_link"])
@pytest.mark.parametrize("kind", ["external","ground"])
def test_floor_old_and_new_labels_never_override_support_identity(link,kind):
    for path in (SCENE+"articulated__floors_hdqgyw_0/base_link",SCENE+"lawn_aztwla_0/base_link",
                 SCENE+"paver_sekqqq_0/base_link","/World/GroundPlane",SCENE+"ground/support"):
        c=spec.classify_contact(link,path,raw_kind=kind)
        assert c==("unexpected_external","non_support_on_ground")


def test_ground_requires_two_independent_identities():
    p=SCENE+"anonymous/body"; wheel=SCENE+"controllable__r1pro/wheel_motor_link1"
    kw=dict(floor_roots=[{"path":p}],raw_kind="ground")
    assert spec.classify_contact(wheel,p+"/tile",**kw).category=="ground_support"
    assert spec.classify_contact(wheel,p,**kw,floor_touching_robot_links=[]).category=="unexpected_external"
    assert spec.classify_contact(wheel,p+"_stand",**kw).category=="unexpected_external"
    assert spec.classify_contact(wheel,SCENE+"floor_lamp/base_link").category=="unexpected_external"


@pytest.mark.parametrize("distance,want", [(0.,True),(.12,True),(.12001,False),(.15,False),(float("nan"),False)])
def test_real_button_zone_binds_matching_measured_hand(distance,want):
    targets={**TARGETS,"toggle_marker":{"position":[1.,2.,3.]}}
    eef={"right":{"position":[1.,2.,3.+distance]},"left":{"position":[1.,2.,3.]}}
    classify=lambda r,t,ee:spec.classify_contact(r,OVEN+"base_link",stage="close_and_cook",targets=t,eef_poses=ee)
    assert (classify(FINGER,targets,eef).category=="expected_task_contact")==want
    assert classify(FINGER,TARGETS,eef).category=="unexpected_external"
    assert classify(FINGER,targets,{"left":eef["left"]}).category=="unexpected_external"
    assert classify(ARM,targets,eef).category=="unexpected_external"


@pytest.mark.parametrize("stage", rules.IDS)
def test_stage_matrix_for_door_counter_and_bag(stage):
    for robot,other,allowed in ((FINGER,OVEN+"link_0",stage in ("open_door","close_and_cook")),
            (ARM,OVEN+"link_0",False),(FINGER,SCENE+"bar_byvbuc_0/base_link",False),
            (FINGER,SCENE+"popcorn_bag_73/base_link",True),(ARM,SCENE+"popcorn_bag_73/base_link",False)):
        assert rules.expected((robot,other),stage,TARGETS) is allowed


def test_online_door_stage_requires_native_edges_and_contiguous_free_placement():
    op=spec.DoorOperation()
    def obs(t,near,opened=False,held=False,inside=False):
        op.observe(t,near,{"open":opened,"held":held,"inside":inside},1/30)
        return op.stage
    assert obs(1,False) is None and obs(2,True)=="open_door"
    assert obs(3,True,True) is None and obs(4,True,False,True,True) is None
    for t in range(5,35):
        assert obs(t,True,True,False,True) is None
    assert obs(35,True,True,False,True)=="close_and_cook"
    assert obs(37,True,True,False,True) is None


def test_episode_partition_self_and_external_events_and_unknown_objects():
    self_a=SCENE+"controllable__r1pro/right_realsense_link";self_b=SCENE+"controllable__r1pro/torso_link2"
    unknown=SCENE+"articulated__new_fixture_xyzabc_0/base_link"
    rows=[]
    for t in (1,6,12,18,24,30,36):
        ps=[]
        if t in (1,6,12,24,30): ps += [pair(self_a,self_b,"self"),pair(self_b,self_a,"self")]
        if t in (6,18): ps += [pair(FINGER,unknown)]
        rows.append(rules.project_motion(dict(event="step",tick=t,spatial_truth={"contacts":sensor(*ps)})))
    ep,ps=rules.episode(36,flow(),rows)
    merged=rules.merge_pairs([{k:[[r,o,n,1] for (r,o),n in cnt.items()] for k,cnt in ps.items()}])
    report=rules.summarize([dict(ep,valid=True)],merged)
    a,b=report["global_metrics"],report["self_collision"]
    assert report["unexpected_external"]==a
    assert (a["any_rate"],a["brief_only_rate"],a["sustained_rate"])==(1,1,0)
    assert (a["brief_events"],a["brief_frames"],a["sustained_events"],a["sustained_frames"])==(2,2,0,0)
    assert (b["brief_events"],b["brief_frames"],b["sustained_events"],b["sustained_frames"])==(1,2,1,3)
    assert b["sustained_events_per_100_steps"]==pytest.approx(100/36)
    assert report["stages"][0]["self_collision"]["sustained_rate"]==1
    assert report["top_self_pairs"][0]["frames"]==5
    assert len(report["top_pairs"])==1 and report["unclassified_external_objects"]==["new_fixture_xyzabc_0"]
    assert report["stages"][0]["top_self_pairs"]==report["top_self_pairs"]


def test_recorded_receiver_keeps_markers_and_sides_for_later_stage_classification(monkeypatch):
    src=sensor(pair(FINGER,OVEN+"base_link"),pair(ARM,SCENE+"floors_0/base_link","ground"))
    monkeypatch.setattr(spatial_truth,"robot_contacts",lambda r,**kw:src)
    targets={**TARGETS,"toggle_marker":{"position":[0,0,0]}};eef={"right":{"position":[.12,0,0]}}
    record=spatial_truth.recorded_robot_contacts(None,targets=targets,eef_poses=eef,stage="close_and_cook")
    assert [p["capture_category"] for p in record["pairs"]]==["expected_task_contact","unexpected_external"]
    row=rules.project_motion({"event":"step","tick":1,"spatial_truth":{
        "contacts":record,"targets":targets,"eef_poses":eef}})
    ep,ps=rules.episode(1,flow(),[row])
    assert ep["global_metrics"]["hit_frames"]==1 and list(ps["global"])==[("right_wrist","floors_0/base_link")]


def test_self_gradient_and_single_tick_repulsion_with_no_external_geometry(model):
    q=np.array([.3,-.6,0,1.59243,-2.00442,-.74489,-2.57450,-.72755,.68450,-2.08982,-1.37326,
                -2.22334,.07953,.77163,.12278,-2.28084,2.00204,-.68501,-.63465,.71166,-1.16389])
    p,_,jac,_=model.geometry(q,jac=True); h,n=wb.self_clearances(p)
    b=wb.Boxes(np.empty((0,3)),np.empty((0,3)),np.zeros(0,bool))
    ana=wb.constraint_rows(np.arange(len(h)),b,jac,None,n)
    numeric=np.stack([(wb.self_clearances(model.geometry(q+d)[0])[0]-
                       wb.self_clearances(model.geometry(q-d)[0])[0])/2e-6 for d in 1e-6*np.eye(21)],axis=1)
    assert np.max(np.abs(ana-numeric))<1e-5
    a=command(q);a[0]=0;ctrl=wb.Avoidance(model);out=ctrl.correct(a,q,b)
    h2=wb.self_clearances(model.geometry(next_q(model,q,out))[0])[0]
    assert ctrl.accepted==1 and h2.min()>h.min()+.005 and ctrl.peak<=wb.CORRECTION_CAP+1e-12
    label="self:left_gripper_link × torso_link2"
    assert label in ctrl.receipt()["top_triggered_pairs"]
    assert np.array_equal(out[[14,22]],a[[14,22]])
    robot=NS(get_position_orientation=lambda:(np.r_[q[:2],0.],[0,0,0,1]),get_joint_positions=lambda:np.r_[q[3:],np.zeros(10)])
    ctrl.indices=list(range(18));ctrl.scene=NS(nearby=lambda base:b)
    acc=NS(robot=robot)
    for _ in range(10): ctrl.step(a,acc)
    start=perf_counter()
    for _ in range(128): ctrl.step(a,acc)
    avg=(perf_counter()-start)*1000/128
    print(f"CPU self full step: {avg:.3f} ms; J err {np.max(abs(ana-numeric)):.2e}; margin {h.min():.6f} -> {h2.min():.6f} m")
    assert avg<5.0


def test_non_support_hand_is_pushed_off_floor_no_other_obstacles(model):
    q=np.array([.3,-.6,0,1.59980,-.15480,-.40976,-.36244,-1.56906,2.10705,2.04920,.24430,-1.76019,
                .98018,-.77895,-3.69476,-2.89290,2.35511,-1.46062,-1.45179,.67998,-.42624])
    b=wb.Boxes(np.empty((0,3)),np.empty((0,3)),np.zeros(0,bool))
    hand=wb.HANDS[1];a=command(q);a[0]=0;ctrl=wb.Avoidance(model)
    z=model.geometry(q)[0][hand,2];out=ctrl.correct(a,q,b)
    assert model.geometry(next_q(model,q,out))[0][hand,2]>z+.003
    assert ctrl.accepted and "right_gripper_link × ground:plane" in ctrl.receipt()["top_triggered_pairs"]


def test_box_masks_match_contract_for_every_stage_and_link():
    points=np.zeros((len(wb.SPHERES),3))
    boxes=wb.Boxes(np.zeros((4,3)),np.ones((4,3)),
        np.array([True,False,False,False]),None,np.array([False,True,False,False]),np.array([False,False,True,False]))
    others=[OVEN+"base_link",OVEN+"link_0",SCENE+"popcorn_bag_73/base_link",SCENE+"bar_byvbuc_0/base_link"]
    context={**TARGETS,"toggle_marker":{"position":[0,0,0]}}
    for stage in (*rules.IDS,None):
        h,_=wb.distances(points,boxes,button_hands=(False,True),stage=stage)
        for i,link in enumerate(wb.NAMES_CP):
            for j,other in enumerate(others):
                assert bool(np.isinf(h[i,j])) == rules.expected((link,other),stage,context,
                    {"right":{"position":[.12,0,0]},"left":{"position":[.15,0,0]}})


def test_thin_unknown_coating_never_exempts_the_arms_or_known_furniture():
    # Near-zero-height broad slab: no fictitious +Z correction for a planar
    # carrier, but wrist/torso/finger still respect its top surface.
    n=len(wb.SPHERES)
    boxes=wb.Boxes(np.array([[-4,-4,-.03]]),np.array([[4,4,.06]]),
                   np.zeros(1,bool), low_overlay=np.ones(1,bool))
    p=np.tile([.2,.4,.08],(n,1)); h,_=wb.distances(p,boxes)
    assert np.isinf(h[wb.BASE_IDS]).all() and (h[wb.FLOOR_IDS]<0).all()
    assert spec.known_external(SCENE+"articulated__bar_byvbuc_0/base_link")
