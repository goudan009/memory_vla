"""Full-task approach proxies use real previous-tick state, never commands."""
from workbench.artifacts.r1pro_control_pose import NAMES
from workbench.artifacts.task40_attempt_pose import summarize


def step(t,command=0,object_key="microwave",dist=.10,with_state=True):
    a=[0.]*23
    a[22]=command
    return dict(tick=t,action=a,joint_positions=[float(t)]*28 if with_state else None,
                robot_pose=dict(position=[float(t),0.,0.],quaternion=[0.,0.,0.,1.]),
                spatial_truth=dict(joint_names=list(NAMES),eef_poses=dict(right=dict(position=[dist,0.,0.])),
                    targets={object_key:dict(position=[0.,0.,0.],reference="object_origin")},
                    task40_interaction=dict(held=False,inside=False,open=False)))


def test_pregrasp_pose_uses_previous_measured_tick():
    data=summarize([step(1),step(2,-1),step(3,-1)])
    m=data["attempts"]["door"]
    assert (m["tick"],m["pose_tick"],m["arm"])==(2,1,"right")
    assert m["pose"]["base_world_m"]==[1.,0.,0.]
    assert m["pose"]["joints"]["right_arm_joint2"]==1.
    assert data["attempts"]["bag"] is None


def test_out_of_range_and_missing_pose_are_not_fabricated():
    data=summarize([step(1,object_key="bag",dist=.22),step(2,-1,"bag",dist=.22)])
    assert data["attempts"]["bag"] is None and data["eligible_arm_ticks"]["bag"]
    data=summarize([step(1,object_key="bag",with_state=False),step(2,-1,"bag")])
    assert data["attempts"]["bag"]["pose"]["joints"] is None


def test_grip_is_reported_separately_from_proxy():
    a=step(1);b=step(2)
    b["spatial_truth"]["task40_interaction"]["microwave_held_by_arm"]={"right":True}
    data=summarize([a,b])
    assert data["attempts"]["door"] is None
    grip=data["first_observed_grip"]["door"]
    assert (grip["tick"],grip["pose_tick"],grip["arms"])==(2,1,["right"])
    assert grip["pose"]["joints"]["right_arm_joint2"]==1.
