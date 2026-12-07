from benchmarks.b1k2026.evaluation.grasp_statistics import summarize


def row(tick, command=1., q=.05, distance=.2, event='step'):
    return {'event': event, 'control_tick': tick, 'action': [0.]*22+[command],
            'physical_state': {'object_poses': {'bag': {'position': [0,0,0]}},
                               'robot_pose': {'position': [0,0,0]}},
            'grasp_kinematics': {'arms': {'right': {
                'gripper_joint_positions': [q,q], 'eef_world_m': [distance,0,0],
                'eef_minus_bag_robot_m': [distance,0,0],
                'distance_to_bag_origin_m': distance}}}}


def test_noise_and_nearest_are_not_closure():
    result = summarize([row(0,event='restored'),row(1,q=.0498),row(2,distance=.1),row(3)])
    assert result['last_closure'] is None
    assert result['nearest']['control_tick'] == 2
    assert result['terminal']['control_tick'] == 3


def test_command_without_movement_is_not_closure():
    result = summarize([row(0,event='restored')]+[row(t,command=-1) for t in range(1,5)])
    assert len(result['command_strokes']) == 1
    assert result['first_closure'] is None
    assert result['first_commanded_attempt']['control_tick'] == 1


def test_first_and_last_are_distinct_strokes():
    rows = [row(0,event='restored')]
    rows += [row(t,command=-1,q=.04) for t in range(1,4)]
    rows += [row(4),row(5)]
    rows += [row(t,command=-1,q=.03) for t in range(6,9)]
    result = summarize(rows)
    assert result['first_closure']['significant_closure']['control_tick'] == 1
    assert result['last_closure']['closure_endpoint']['control_tick'] == 6
    assert result['last_closure']['closure_endpoint']['distance_to_bag_origin_cm'] == 20


def test_single_tick_or_nonconsecutive_drop_is_not_sustained():
    result = summarize([row(0,event='restored'),row(1,-1,.04),row(3,-1,.04),row(5,-1,.04)])
    assert result['first_closure'] is None
