"""CPU-only measurements from saved stage logs; never changes rollout results.

R1Pro smooth position control maps [-1, 1] to finger q [0, .05] m.
An operational closure requires a >=5 mm command AND measured per-finger
mean displacement, sustained for three saved control ticks. This is a
measurement definition, not a contact/grasp or task-success predicate.
"""
import argparse
import json
from pathlib import Path


DEFINITION = {
    'reference': 'right_eef_link origin from get_eef_position minus bag object origin; not verified contact center',
    'axes': 'instantaneous robot base: +x forward, +y left, +z up',
    'command_index': 22,
    'finger_open_m': .05,
    'minimum_command_displacement_m': .005,
    'minimum_measured_mean_finger_displacement_m': .005,
    'minimum_consecutive_control_ticks': 3,
    'event_position': 'first tick of sustained >=5mm measured closure; endpoint is first tick within 0.1mm of stroke minimum q',
    'success': 'not inferred here; native stage_diagnostics is authoritative',
}


def measurement(row):
    arm = row['grasp_kinematics']['arms']['right']
    q = arm['gripper_joint_positions']
    physical = row['physical_state']
    pose = physical['robot_pose']
    bag_base = None
    if 'quaternion' in pose:
        x,y,z,w = pose['quaternion']
        rotation = ((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),
                    (2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),
                    (2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)))
        relative = [p-b for p,b in zip(physical['object_poses']['bag']['position'],pose['position'])]
        bag_base = [100*sum(rotation[j][i]*relative[j] for j in range(3)) for i in range(3)]
    return {
        'control_tick': row['control_tick'],
        'monotonic_s': row.get('monotonic_s'),
        'eef_world_m': arm['eef_world_m'],
        'bag_world_pose': physical['object_poses']['bag'],
        'bag_base_cm': bag_base,
        'robot_world_pose': physical['robot_pose'],
        'eef_minus_bag_base_cm': [100*v for v in arm['eef_minus_bag_robot_m']],
        'distance_to_bag_origin_cm': 100*arm['distance_to_bag_origin_m'],
        'mean_finger_q_m': sum(q)/len(q),
        'right_gripper_command': row.get('action', [None]*23)[22],
    }


def summarize(rows):
    initial = next((r for r in rows if r.get('event') == 'restored'), None)
    steps = [r for r in rows if r.get('event') == 'step' and 'grasp_kinematics' in r]
    points = [measurement(r) for r in steps]
    strokes = []
    active = []
    baseline = measurement(initial)['mean_finger_q_m'] if initial else None
    previous = baseline

    def finish():
        if not active:
            return
        consecutive = []
        significant = None
        for p in active:
            if baseline is not None and baseline-p['mean_finger_q_m'] >= .005-1e-9:
                if consecutive and p['control_tick'] != consecutive[-1]['control_tick']+1:
                    consecutive.clear()
                consecutive.append(p)
                if len(consecutive) == 3 and significant is None:
                    significant = consecutive[0]
            else:
                consecutive.clear()
        minimum = min(p['mean_finger_q_m'] for p in active)
        endpoint = next(p for p in active if p['mean_finger_q_m'] <= minimum+.0001)
        strokes.append({'command_onset': active[0], 'pre_stroke_mean_q_m': baseline,
                        'significant_closure': significant,
                        'closure_endpoint': endpoint if significant else None})

    for p in points:
        # A 0.2 change from +1 commands 5mm inward motion in smooth mode.
        closing = p['right_gripper_command'] is not None and p['right_gripper_command'] <= .8
        if closing:
            if not active:
                baseline = previous
            active.append(p)
        else:
            finish()
            active = []
        previous = p['mean_finger_q_m']
    finish()
    events = [s for s in strokes if s['significant_closure'] is not None]
    return {
        'definition': DEFINITION,
        'initial': measurement(initial) if initial else None,
        'actual_steps': len(steps),
        'unit_stop': next((r for r in reversed(rows) if r.get('event') == 'unit_stop'), None),
        'closure_status': 'measured_closure' if events else 'no_significant_measured_closure',
        'command_strokes': strokes,
        'first_commanded_attempt': strokes[0]['command_onset'] if strokes else None,
        'last_commanded_attempt': strokes[-1]['command_onset'] if strokes else None,
        'first_closure': events[0] if events else None,
        'last_closure': events[-1] if events else None,
        'nearest': min(points, key=lambda p: p['distance_to_bag_origin_cm']) if points else None,
        'terminal': points[-1] if points else None,
        'command_range': [min(p['right_gripper_command'] for p in points),
                          max(p['right_gripper_command'] for p in points)] if points else None,
        'mean_finger_q_range_m': [min(p['mean_finger_q_m'] for p in points),
                                max(p['mean_finger_q_m'] for p in points)] if points else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path)
    args = parser.parse_args()
    result = {}
    for path in args.logs:
        result[str(path)] = summarize([json.loads(line) for line in path.read_text().splitlines() if line])
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
