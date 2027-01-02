"""Read-only native spatial observations, never policy input.
Object origins and simulator interaction markers are explicitly distinct.
Unknown geometry is omitted rather than fabricated.
"""
import math
import re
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


def _path_is_same_or_descendant(path, root):
    """Match a registered prim and its children, never a similarly named path."""
    if not isinstance(path, str) or not isinstance(root, str) or not root:
        return False
    root = root.rstrip("/") or "/"
    return path == root or (root != "/" and path.startswith(root + "/"))


def _link_prim_path(link):
    value = getattr(link, "prim_path", None)
    return str(value) if value is not None else None


def _registered_floor_roots(scene, sim):
    """Return only runtime-registered support roots, plus the explicit plane."""
    roots = []
    plane = getattr(sim, "floor_plane", None)
    plane_path = _link_prim_path(plane)
    if plane_path:
        roots.append((plane_path, "sim.floor_plane"))

    objects = getattr(scene, "objects", None)
    if not objects:
        objects = []
        registry = getattr(scene, "object_registry", None)
        if callable(registry):
            try:
                objects = registry("category", "floors", default_val=[])
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
                objects = []
    for obj in objects:
        if getattr(obj, "category", None) != "floors":
            continue
        links = getattr(obj, "links", None)
        values = links.values() if isinstance(links, dict) else ()
        found = False
        for link in values:
            path = _link_prim_path(link)
            if path:
                roots.append((path, "scene.category=floors.link"))
                found = True
        if not found:
            path = _link_prim_path(obj)
            if path:
                roots.append((path, "scene.category=floors.object"))
    return tuple(dict.fromkeys(roots))


def _floor_touching_link_paths(robot, paths):
    """Resolve support links through the robot's runtime locomotion binding."""
    names = getattr(robot, "floor_touching_base_link_names", ())
    if callable(names):
        try:
            names = names()
        except (AttributeError, TypeError, RuntimeError, ValueError):
            names = ()
    links = getattr(robot, "links", {})
    result = set()
    for name in names if isinstance(names, (list, tuple, set)) else ():
        link = links.get(name) if isinstance(links, dict) else None
        path = _link_prim_path(link)
        if path in paths:
            result.add(path)
    return result


def robot_contacts(robot):
    """Read current rigid contacts from the pinned native contact matrix.

    A zero-row/missing view is UNKNOWN, not absence of collision. The query
    includes robot rigid sensor links; unreported bodies and force are unknown.
    """
    try:
        import omnigibson as og
        from omnigibson.utils.usd_utils import RigidContactAPI
        scene=getattr(robot,"scene",None)
        ids=[i for i,x in enumerate(og.sim.scenes) if x is scene]
        if len(ids)!=1:return dict(available=False,reason="logical robot scene unavailable")
        idx=ids[0]
        paths={str(path) for path in robot.link_prim_paths}
        if not paths or RigidContactAPI.get_contact_matrix_shape(idx) is None:
            return dict(available=False,reason="native contact view unavailable")
        rows=RigidContactAPI.get_contact_row_indices(idx,paths)
        if rows.numel()==0:return dict(available=False,reason="robot contact sensors absent")
        pairs=RigidContactAPI.get_contact_pairs(idx,query_set=paths,with_set=None,current_only=True)
        floor_roots=_registered_floor_roots(scene,og.sim)
        floor_links=_floor_touching_link_paths(robot,paths)
        result=[]
        for raw_a,raw_b in sorted(pairs):
            a,b=str(raw_a),str(raw_b)
            if a in paths:
                robot_link,other_link=a,b
            elif b in paths:
                robot_link,other_link=b,a
            else:
                continue
            if other_link in paths:
                kind="self";ground_match=None
            elif robot_link in floor_links:
                ground_match=next(((root,source) for root,source in floor_roots
                                   if _path_is_same_or_descendant(other_link,root)),None)
                kind="ground" if ground_match is not None else "external"
            else:
                ground_match=None
                kind="external"
            result.append(dict(robot_link=robot_link,other_link=other_link,kind=kind,
                               raw_pair=[a,b],ground_match=ground_match[0] if ground_match else None,
                               ground_match_source=ground_match[1] if ground_match else None))
        return dict(available=True,source="RigidContactAPI.current_only",sensor_rows=int(rows.numel()),
                    robot_link_count=len(paths),pairs=result,
                    floor_roots=[dict(path=root,source=source) for root,source in floor_roots],
                    floor_touching_robot_links=sorted(floor_links))
    except Exception as exc:
        return dict(available=False,reason=type(exc).__name__)


# USD object path components, not arbitrary substrings (flooring, floor lamps,
# ground coffee, microwave stands, etc. are not wildcard matches).
_GROUND = re.compile(r"(?:floors(?:_.*)?|(?:floor|ground)(?:_?(?:plane|tiles?|surface|mesh|collision))?(?:_(?:[a-z]{6}_)?\d+)?)$", re.I)
_SELF = re.compile(r"(?:robot_r1(?:pro)?|controllable__r1pro)(?:_.*)?$", re.I)


def recorded_kind(kind, other):
    if kind != "external":
        return kind
    components = other.strip("/").split("/")
    if any(_SELF.fullmatch(part) for part in components):
        return "self"
    if any(_GROUND.fullmatch(part) for part in components):
        return "ground"
    return kind


def recorded_robot_contacts(robot):
    """Full-task analytics classification; intervention/support gates stay strict."""
    result = robot_contacts(robot)
    for pair in result.get("pairs", ()):
        kind = recorded_kind(pair["kind"], pair["other_link"])
        if kind == "external":
            # Runtime registered floor paths may not be identifiable by name.
            match = next((r for r in result.get("floor_roots", ())
                          if _path_is_same_or_descendant(pair["other_link"], r["path"])), None)
            if match:
                kind = "ground"
                pair.update(ground_match=match["path"], ground_match_source=match["source"])
        if kind != pair["kind"]:
            pair["support_gate_kind"] = pair["kind"]
            pair["kind"] = kind
            if kind == "ground" and not pair.get("ground_match_source"):
                pair["ground_match_source"] = "recorded_floor_path"
    return result
