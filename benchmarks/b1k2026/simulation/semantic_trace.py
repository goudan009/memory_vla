"""Physical boundary observations for cross-version raw replay diagnostics.

No flattened state-vector equivalence claim, no state injection or tolerance
defaults. The trace documents actual native states, not certified snapshots.
"""
from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS


def boundary_frames(requests, limit):
    frames={0,limit}
    for row in requests:
        for key in ("start_action_index","end_action_index_exclusive"):
            frame=row[key]
            if type(frame) is not int or frame<0:
                raise ValueError("invalid source boundary")
            if frame<=limit:
                frames.add(frame)
    return frames


def physical_observation(env, frame):
    from omnigibson.object_states import Open, Inside, OnTop, ToggledOn
    from omnigibson.controllers.controller_base import IsGraspingState
    if len(env.robots)!=1 or len(env.robots[0])!=1:
        raise ValueError("expected one native robot in one scene")
    robot=env.robots[0][0]
    objects={k:env.scene.object_registry("name",name) for k,name in OBJECTS.items()}
    if any(obj is None for obj in objects.values()):
        raise ValueError("audited Task40 object missing")
    def pose(obj):
        p,q=obj.get_position_orientation()
        return dict(position=p.detach().cpu().tolist(),quaternion=q.detach().cpu().tolist())
    microwave,bag,bar=(objects[k] for k in ("microwave","bag","bar"))
    grasps={str(arm):robot.is_grasping(arm,candidate_obj=bag) for arm in robot.arm_names}
    return dict(frame=frame,robot_pose=pose(robot),
        joint_positions=robot.get_joint_positions().detach().cpu().tolist(),
        joint_velocities=robot.get_joint_velocities().detach().cpu().tolist(),
        object_poses={k:pose(v) for k,v in objects.items()},
        truth=dict(open=bool(microwave.states[Open].get_value()),
            inside=bool(bag.states[Inside].get_value(microwave)),
            on_bar=bool(bag.states[OnTop].get_value(bar)),
            toggled_on=bool(microwave.states[ToggledOn].get_value()),
            held=any(v==IsGraspingState.TRUE for v in grasps.values()),
            grasp_unknown=any(v==IsGraspingState.UNKNOWN for v in grasps.values())),
        grasp_by_arm={k:str(v) for k,v in grasps.items()})
