"""CPU checks for evaluation-only grasp coordinates and first events."""
import math
from types import SimpleNamespace

from benchmarks.b1k2026.evaluation.stage_native import grasp_kinematics, update_grasp_events


class Values:
    def __init__(self, values):
        self.values = values
    def detach(self):
        return self
    def cpu(self):
        return self
    def tolist(self):
        return self.values


def test_world_errors_rotate_to_base_left_axis_without_changing_state():
    robot = SimpleNamespace(arm_names=['left'],
        get_eef_position=lambda arm: Values([0, 1.05, 1]),
        gripper_control_idx={'left': Values([0, 1])})
    physical = dict(object_poses={'bag': {'position': [0, 1, 1]}},
        robot_pose={'quaternion': [0, 0, math.sqrt(0.5), math.sqrt(0.5)]},
        joint_positions=[0.05, 0.05])
    row = grasp_kinematics(robot, physical)['arms']['left']
    assert abs(row['eef_minus_bag_robot_m'][0]-0.05) < 1e-12
    assert abs(row['eef_minus_bag_robot_m'][1]) < 1e-12
    assert physical['joint_positions'] == [0.05, 0.05]


def test_first_events_use_measured_closing_and_preserve_missing_events():
    events, previous = {}, {}
    def m(distance, q):
        return {'arms': {'left': dict(distance_to_bag_origin_m=distance,
                                      gripper_joint_positions=[q, q])}}
    update_grasp_events(events, previous, m(0.3, 0.05), 0)
    assert events['left'] == {}
    update_grasp_events(events, previous, m(0.2, 0.04), 1)
    update_grasp_events(events, previous, m(0.08, 0.03), 2)
    update_grasp_events(events, previous, m(0.06, 0.02), 3)
    assert events['left']['first_observed_closing']['control_tick'] == 1
    assert events['left']['first_within_10cm']['control_tick'] == 2
