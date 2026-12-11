"""Task40 physical predicates for the audited eight semantic positions.

Navigation uses an explicitly calibrated native replay target and tolerances,
never a demonstration frame counter. This module does not certify thresholds
or enable execution. The binding and restore receipt must be verified locally.
"""
import math
from .stage_runner import InvalidStageState

STAGE_IDS = (
    'task040_a0a78df61be3', 'task040_8f4e844fcf43',
    'task040_ab4451098817', 'task040_1967bff4ce71',
    'task040_614082a26265', 'task040_188a33b94c78',
    'task040_ffd654eaff30', 'task040_b57d225aa65a',
)
OBJECTS = dict(microwave='microwave_hjjxmi_0', bag='popcorn_bag_73', bar='bar_byvbuc_0')


def read_candidate_grasps(robot, candidate):
    """Read native per-arm grasp enums, never cast an enum to bool."""
    return {str(arm): robot.is_grasping(arm, candidate_obj=candidate)
            for arm in robot.arm_names}


def read_object_truth(objects, grasps, states, grasp_state):
    """Common read-only adapter for native OmniGibson state APIs.

    Stage checks reject unknown grasp state separately; diagnostic traces
    preserve it. This is not a new grasp detector or a policy input.
    """
    Open, Inside, OnTop, ToggledOn = states
    microwave, bag, bar = (objects[k] for k in ('microwave', 'bag', 'bar'))
    return dict(open=bool(microwave.states[Open].get_value()),
        inside=bool(bag.states[Inside].get_value(microwave)),
        on_bar=bool(bag.states[OnTop].get_value(bar)),
        toggled_on=bool(microwave.states[ToggledOn].get_value()),
        held=any(v == grasp_state.TRUE for v in grasps.values()),
        grasp_unknown=any(v == grasp_state.UNKNOWN for v in grasps.values()))


def _index(stage_id):
    try:
        return STAGE_IDS.index(stage_id)
    except ValueError as exc:
        raise InvalidStageState('unknown audited Task40 stage') from exc


def stage_goal(stage_id, truth):
    """Pure physical truth reduction, shared by online execution and replay."""
    index = _index(stage_id)
    opened, inside, held = truth['open'], truth['inside'], truth['held']
    if index in (0, 2):
        return truth['at_navigation_target'] and not held
    if index == 1:
        return opened
    if index == 3:
        return held and not truth['on_bar'] and not inside
    if index == 4:
        return truth['at_navigation_target'] and held and opened
    if index == 5:
        return inside and not held and opened
    if index == 6:
        return not opened and inside and not held
    return truth['toggled_on'] and not opened and inside and not held


def stage_precondition(stage_id, truth):
    index = _index(stage_id)
    if index == 0:
        return not truth['held'] and not truth['inside'] and not truth['toggled_on']
    if index == 1:
        return not truth['held'] and not truth['toggled_on']
    if index in (2, 3):
        return truth['open'] and truth['on_bar'] and not truth['held']
    if index in (4, 5):
        return truth['open'] and truth['held'] and not truth['inside']
    if index == 6:
        return truth['inside'] and not truth['held'] and not truth['toggled_on']
    return truth['inside'] and not truth['held'] and not truth['open']


def navigation_reached(position, quaternion, target):
    """XY and wrapped yaw agreement with a native replay calibration record."""
    if target.get('calibration_verified') is not True:
        raise InvalidStageState('navigation target lacks native replay calibration')
    xy, yaw = target['xy'], target['yaw']
    distance, angle = target['position_tolerance_m'], target['yaw_tolerance_rad']
    values = [*xy, yaw, distance, angle, *position, *quaternion]
    if (len(xy) != 2 or len(position) != 3 or len(quaternion) != 4
            or not all(math.isfinite(float(v)) for v in values)
            or not 0 < distance or not 0 < angle <= math.pi):
        raise InvalidStageState('invalid navigation calibration/robot pose')
    x, y, z, w = map(float, quaternion)
    if abs(x*x+y*y+z*z+w*w-1) > 1e-3:
        raise InvalidStageState('invalid robot orientation')
    actual_yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    error = abs(math.atan2(math.sin(actual_yaw-yaw), math.cos(actual_yaw-yaw)))
    return math.hypot(float(position[0])-xy[0], float(position[1])-xy[1]) <= distance and error <= angle


class Task40Predicates:
    """Read the pinned post2 object-state and candidate-specific grasp APIs.

    Object names must match the audited scene. No nearest-object fallback and
    no conversion of IsGraspingState.FALSE (-1, truthy) to successful grasp.
    """
    def __init__(self, scene, robot, goals):
        from omnigibson.object_states import Open, Inside, OnTop, ToggledOn
        from omnigibson.controllers.controller_base import IsGraspingState
        self.states = Open, Inside, OnTop, ToggledOn
        self.grasp_state = IsGraspingState
        self.robot, self.goals = robot, goals
        self.objects = {key: scene.object_registry('name', name) for key, name in OBJECTS.items()}
        if any(obj is None for obj in self.objects.values()) or robot.grasping_mode != 'assisted':
            raise InvalidStageState('Task40 requires the audited objects and assisted R1Pro grasping')

    def truth(self, goal_ref):
        try:
            goal = self.goals[goal_ref]
            stage_id = goal['stage_id']
            index = _index(stage_id)
            grasps = read_candidate_grasps(self.robot, self.objects['bag'])
            if any(v == self.grasp_state.UNKNOWN for v in grasps.values()):
                raise InvalidStageState('unknown candidate-specific grasp truth')
            at_target = False
            if index in (0, 2, 4):
                position, quaternion = self.robot.get_position_orientation()
                at_target = navigation_reached(position.tolist(), quaternion.tolist(), goal['navigation'])
            truth = read_object_truth(self.objects, grasps, self.states, self.grasp_state)
            truth.pop('grasp_unknown')
            return dict(truth, at_navigation_target=at_target)
        except InvalidStageState:
            raise
        except (KeyError, AttributeError, TypeError, ValueError, RuntimeError) as exc:
            raise InvalidStageState('Task40 physical truth unavailable: '+str(exc)) from exc

    def goal(self, goal_ref):
        return stage_goal(self.goals[goal_ref]['stage_id'], self.truth(goal_ref))

    def precondition(self, stage):
        ref = stage['goal_ref']
        if self.goals.get(ref, {}).get('stage_id') != stage['stage_id']:
            raise InvalidStageState('stage/goal binding mismatch')
        return stage_precondition(stage['stage_id'], self.truth(ref))
