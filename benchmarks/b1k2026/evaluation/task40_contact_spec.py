"""Task40 physical contact contract, independent of OG, NumPy and outcomes.

Define exemptions *before* evaluation by physical necessity. Never infer an
exemption from the frequency of contact in successful or unsuccessful runs.
"""
import math
import re
from typing import NamedTuple

SPEC_VERSION = "task40-contact-spec-v2"
BUTTON_ZONE_RADIUS = 0.12
BRIEF_MAX_SAMPLES, SUSTAINED_MIN_SAMPLES = 2, 3
SUPPORT_LINK_NAMES = frozenset(f"wheel_motor_link{i}" for i in (1, 2, 3))
GROUND_CATEGORIES = frozenset(("floor", "floors", "ground", "lawn", "paver", "rug", "carpet", "driveway"))
GROUND_PATH_RE = re.compile(
    r"(?:floors(?:_.*)?|(?:floor|ground)(?:_?(?:plane|tiles?|surface|mesh|collision))?"
    r"(?:_(?:[a-z]{6}_)?\d+)?|(?:lawn|paver|rug|carpet|driveway)(?:_(?:[a-z]{6}_)?\d+)?)$", re.I)
SELF_PATH_RE = re.compile(r"(?:robot_r1(?:pro)?|controllable__r1pro)(?:_.*)?$", re.I)
DOOR_STAGES = frozenset(("open_door", "close_and_cook"))
# Known inventory is for disclosure ONLY; not an exemption list.
FURNITURE = frozenset(("bar", "counter", "countertop", "cabinet", "bottom_cabinet",
                       "top_cabinet", "stove", "oven", "table", "shelf", "fridge",
                       "dishwasher", "sink", "stool", "shelving_unit", "coffee_table"))
KNOWN_OBJECTS = FURNITURE | GROUND_CATEGORIES | {"microwave", "popcorn", "popcorn_bag",
    "wall", "walls", "ceiling", "ceilings", "window", "door", "burner"}
_BAG = re.compile(r"popcorn(?:__?bag)?(?:\.n\.\d+_?\d*|_(?:[a-z]{6}_)?\d+)?$")
_OVEN = re.compile(r"microwave(?:\.n\.\d+_?\d*|_(?:[a-z]{6}_)?\d+)?$")


class Contact(NamedTuple):
    category: str
    reason: str


def parts(path):
    return [p.removeprefix("articulated__") for p in str(path or "").lower().strip("/").split("/")]


def ground_path(path, roots=()):
    for root in roots or ():
        root = root.get("path") if isinstance(root, dict) else root
        if isinstance(root, str) and (root := root.rstrip("/")) and (path == root or path.startswith(root+"/")):
            return True
    return any(GROUND_PATH_RE.fullmatch(p) for p in parts(path))


def self_path(path):
    return any(SELF_PATH_RE.fullmatch(p) for p in parts(path))


def object_name(path):
    names = parts(path)
    for i, name in enumerate(names[:-1]):
        if name == "scene" or re.fullmatch(r"scene_\d+", name):
            return names[i+1]
    return names[-2] if len(names)>1 else names[0]


def object_category(name):
    return re.sub(r"(?:_(?:[a-z]{6}_)?\d+|\.n\.\d+_?\d*)$", "", name).replace("__", "_")


def known_external(path):
    return ground_path(path) or object_category(object_name(path)) in KNOWN_OBJECTS


def _bound(obj, targets, key, pattern):
    name = targets.get(key) if isinstance(targets,dict) else None
    if isinstance(name, dict):
        name = name.get("object_name")
    return obj == parts(name)[-1] if name else bool(pattern.fullmatch(obj))


def in_button_zone(eef, marker):
    """Both are measured 3D world positions; missing/nonfinite evidence fails closed."""
    try:
        return (len(eef) == len(marker) == 3 and all(math.isfinite(x) for x in (*eef,*marker))
                and math.dist(eef, marker) <= BUTTON_ZONE_RADIUS + 1e-12)
    except (TypeError, ValueError, OverflowError):
        return False


def task_region(is_bag, is_microwave, link):
    if is_bag:
        return "bag"
    if is_microwave:
        return {"base_link":"shell", "link_0":"door"}.get(link)
    return None


def hand_permissions(stage, near_button):
    """Shared by classification and by the live geometry mask. Only for fingers/grippers."""
    return {"bag":True, "door":stage in DOOR_STAGES, "shell":bool(near_button)}


def support_planar_sphere(name):
    # Geometric exception ONLY: the base has no vertical control axis.
    return name == "base_link" or name in SUPPORT_LINK_NAMES


def ground_overlay(lo, hi):
    # Geometry-only fallback for broad, thin, near-ground slabs, never a reporting exemption.
    return hi[2] <= 0.06 and min(hi[0]-lo[0], hi[1]-lo[1]) > 2*(hi[2]-lo[2])



FLOOR_Z = 0.0  # world plane in the registered Task40 kitchen
SAFE_SELF = 0.02
DISTAL_LINKS = ("arm_link4", "arm_link5", "arm_link6", "realsense_link", "gripper_link")
BODY_LINKS = ("base_link", "torso_link1", "torso_link2")


def self_sphere_pairs(names):
    """Distal vs base/torso and distal vs opposite distal only; exclude adjacent links."""
    arms = [[i for i,name in enumerate(names) if name in {side+"_"+link for link in DISTAL_LINKS}]
            for side in ("left","right")]
    body = [i for i,name in enumerate(names) if name in BODY_LINKS]
    return [(i,j) for distal in arms for i in distal for j in body] + [(i,j) for i in arms[0] for j in arms[1]]


def classify_contact(robot_link, other_link, *, raw_kind=None, stage=None, targets=None,
                     eef_poses=None, floor_roots=(), floor_touching_robot_links=None):
    """Return one exclusive category plus reason. An explicit empty support list is authoritative."""
    eff = parts(robot_link)[-1]
    if raw_kind == "self" or self_path(other_link):
        return Contact("self_collision", "robot_self_pair")
    if ground_path(other_link, floor_roots):
        support = (SUPPORT_LINK_NAMES if floor_touching_robot_links is None else
                   {parts(link)[-1] for link in floor_touching_robot_links if isinstance(link,str)})
        if eff in support:
            return Contact("ground_support", "support_wheel_on_floor")
        return Contact("unexpected_external", "non_support_on_ground")
    if "finger" in eff or "gripper" in eff:
        obj = object_name(other_link)
        names = parts(other_link)
        i = names.index(obj)
        link = other_link.lower().strip("/").split("/")[i+1] if i+1 < len(names) else ""
        region = task_region(_bound(obj,targets,"bag",_BAG), _bound(obj,targets,"microwave",_OVEN), link)
        if region:
            side = eff.split("_")[0]
            eef = eef_poses.get(side) if isinstance(eef_poses,dict) and side in ("left","right") else None
            marker = targets.get("toggle_marker") if isinstance(targets,dict) else None
            near = region == "shell" and in_button_zone(
                eef.get("position") if isinstance(eef,dict) else None,
                marker.get("position") if isinstance(marker,dict) else None)
            if hand_permissions(stage,near)[region]:
                return Contact("expected_task_contact", {"bag":"gripper_on_bag","door":"gripper_on_mw_door_op",
                              "shell":"gripper_in_mw_button_zone"}[region])
            if region == "shell":
                return Contact("unexpected_external", "gripper_on_mw_body_outside_button")
        if object_category(obj) in FURNITURE:
            return Contact("unexpected_external", "gripper_on_countertop" if object_category(obj)
                           in {"bar","counter","countertop","table","stove","oven"} else "gripper_on_furniture")
    return Contact("unexpected_external", "external_obstacle")


class DoorOperation:
    """Conservative online witness; no new physics reads. State belongs to one episode."""
    def __init__(self):
        self.stage = self.prev_near = self.prev_held = self.release = self.tick = None
        self.approached = self.opened = False

    def observe(self, tick, near, truth, seconds_per_tick):
        if self.tick is None or tick != self.tick+1:
            self.release = self.prev_held = self.prev_near = None
        self.tick = tick
        if near is True and self.prev_near is False:
            self.approached = True
        self.prev_near = near
        self.opened |= truth.get("open") is True
        held,inside = truth.get("held"),truth.get("inside")
        if held is not False or inside is not True:
            self.release = None
        elif self.prev_held is True:
            self.release = tick
        self.prev_held = held
        if self.release is not None and seconds_per_tick and (tick-self.release)*seconds_per_tick >= 1.0:
            self.stage = "close_and_cook"
        elif self.approached and near is True and not self.opened and truth.get("open") is False and held is False:
            self.stage = "open_door"
        else:
            self.stage = None
