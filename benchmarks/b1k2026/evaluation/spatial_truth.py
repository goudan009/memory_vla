"""Read-only native spatial observations, never policy input.
Object origins and simulator interaction markers are explicitly distinct.
Unknown geometry is omitted rather than fabricated.
"""
import math
from .common_motion import vector

def pose(value):
    p,q=map(vector,value)
    if len(p)!=3 or len(q)!=4 or not math.isclose(math.sqrt(sum(x*x for x in q)),1.,abs_tol=1e-3):
        raise ValueError("invalid native world pose")
    return dict(position=p,quaternion=q)

def read_pose(getter):
    try:
        return pose(getter())
    except (AttributeError,KeyError,TypeError,ValueError,RuntimeError):
        return None

def robot_spatial(robot):
    if robot is None:return {}
    out={}
    base=read_pose(robot.get_position_orientation)
    if base is not None:out["robot_pose"]=base
    arms={}
    for arm in getattr(robot,"arm_names",()):
        value=read_pose(lambda:robot.get_eef_pose(arm))
        if value is not None:arms[str(arm)]=value
    if arms:out["eef_poses"]=arms
    return out

def task40_targets(scene):
    """Exact registered Task40 objects; marker is simulator toggle truth.
    Never substitute nearest object or assume an unverified handle contact.
    """
    from .task40_predicates import OBJECTS
    if scene is None:return {}
    result={}
    for key,name in OBJECTS.items():
        try:obj=scene.object_registry("name",name)
        except (AttributeError,KeyError,TypeError,ValueError,RuntimeError):continue
        if obj is None or getattr(obj,"name",None)!=name:continue
        origin=read_pose(obj.get_position_orientation)
        if origin is None:continue
        result[key]=dict(**origin,reference="object_origin",object_name=name)
        if key=="microwave":
            try:
                from omnigibson.object_states import ToggledOn
                state=obj.states[ToggledOn]
                marker=getattr(state,"marker",None)
                if marker is None:marker=getattr(state,"visual_marker",None)
                if marker is None:raise AttributeError("toggle marker unavailable")
                actual=read_pose(marker.get_position_orientation)
                if actual is not None:
                    result["toggle_marker"]=dict(**actual,reference="simulator_toggle_marker",object_name=name)
            except (ImportError,AttributeError,KeyError,TypeError,ValueError,RuntimeError):pass
    return result

def stage_target(stage_id,targets):
    from .task40_predicates import STAGE_IDS
    if stage_id not in STAGE_IDS:return None
    index=STAGE_IDS.index(stage_id)
    key=("microwave","microwave","bag","bag","microwave","microwave","microwave","microwave")[index]
    kind=("navigation","door_open","navigation","grasp","navigation","placement","door_close","toggle")[index]
    actual=targets.get("toggle_marker") if index==7 else None
    origin=targets.get(key)
    return dict(stage_id=stage_id,key=key,operation=kind,
        object_origin=origin,operation_pose=actual,
        operation_pose_status="simulator_marker" if actual is not None else "unregistered")
