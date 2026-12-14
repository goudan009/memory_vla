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

def task40_targets(scene, *, objects=None):
    """Exact registered Task40 objects; marker is simulator toggle truth.
    Never substitute nearest object or assume an unverified handle contact.
    """
    from .task40_predicates import OBJECTS
    if scene is None and objects is None:return {}
    result={}
    for key,default_name in OBJECTS.items():
        if objects is not None:
            obj=objects.get(key)
            name=getattr(obj,"name",None)
            if obj is None or not isinstance(name,str):continue
        else:
            name=default_name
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


def task40_scope_objects(accessor):
    """Resolve the official BDDL entities of THIS episode, never nearest objects."""
    task=accessor.shared_env.task
    if task.activity_name!="make_microwave_popcorn":
        return None
    scope=accessor.object_scope
    out={}
    for key,entity_name in (("microwave","microwave.n.02_1"),
                            ("bag","popcorn__bag.n.01_1"),
                            ("bar","countertop.n.01_1")):
        entity=scope.get(entity_name)
        if entity is not None and getattr(entity,"exists",True):
            obj=getattr(entity,"unwrapped",entity)
            if obj is not None:out[key]=obj
    return out


def runtime_joint_names(robot):
    """Only publish explicit runtime DOF names, not dictionary insertion order."""
    for owner,name in ((robot,"joint_names"),(getattr(robot,"_articulation_view",None),"dof_names")):
        try:
            v=getattr(owner,name,None)
            if callable(v):v=v()
            if isinstance(v,(list,tuple)) and v and all(isinstance(n,str) for n in v) and len(set(v))==len(v):
                return list(v)
        except (AttributeError,TypeError,RuntimeError,ValueError):pass
    return None


def task40_interaction(robot, objects, legacy):
    """Measured object and grasp state. Do not equate microwave grasp with handle contact."""
    if objects is None:return {}
    out={}
    if getattr(legacy,"status",None)=="recorded":
        checks=legacy.current or {}
        for dst,src in (("open","microwave_opened"),("inside","popcorn_bag_in_microwave"),
                        ("toggled_on","microwave_turned_on")):
            if type(checks.get(src)) is bool:out[dst]=checks[src]
        if type(checks.get("popcorn_bag_picked_up")) is bool:
            out["on_bar"]=not checks["popcorn_bag_picked_up"]
    microwave=objects.get("microwave");bag=objects.get("bag");bar=objects.get("bar")
    # Use native state readbacks if the legacy observation is unavailable.
    try:
        from omnigibson.object_states import Open,Inside,OnTop,ToggledOn
        for key,obj,state,args in (("open",microwave,Open,()),
                ("inside",bag,Inside,(microwave,)),("on_bar",bag,OnTop,(bar,)),
                ("toggled_on",microwave,ToggledOn,())):
            if key in out or obj is None or any(v is None for v in args):continue
            try:out[key]=bool(obj.states[state].get_value(*args))
            except (AttributeError,KeyError,RuntimeError,TypeError,ValueError):pass
    except ImportError:pass
    try:
        from omnigibson.controllers.controller_base import IsGraspingState
        for key,obj in (("bag",bag),("microwave",microwave)):
            if obj is None:continue
            values={}
            for arm in getattr(robot,"arm_names",()):
                try:
                    v=robot.is_grasping(arm,candidate_obj=obj)
                    values[str(arm)]=True if v==IsGraspingState.TRUE else False if v==IsGraspingState.FALSE else None
                except (AttributeError,KeyError,TypeError,RuntimeError,ValueError):
                    values[str(arm)]=None
            if values:out[key+"_held_by_arm"]=values
            if key=="bag" and values:
                out["held"]=True if True in values.values() else False if all(v is False for v in values.values()) else None
                out["grasp_unknown"]=any(v is None for v in values.values())
    except ImportError:pass
    if microwave is not None:
        try:
            from .isaac_stage_backend import microwave_door_readback
            readback=microwave_door_readback(microwave)
            out["door_angle_rad"]=readback["angle_rad"]
            out["door_fraction"]=readback["fraction"]
        except (ImportError,AttributeError,KeyError,RuntimeError,TypeError,ValueError):pass
    return out
