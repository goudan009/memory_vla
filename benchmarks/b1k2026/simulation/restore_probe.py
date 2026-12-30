"""Execute a bounded raw-state compatibility probe inside a Workbench job.

Uses the fixed native simulator and recorded scene/controller without editing
the upstream or suppressing asset/schema checks. A failed scene load is a real
failed preflight, never a certified snapshot. No model or policy is loaded.
"""
import argparse
import copy
from importlib import import_module
import json
import math
import re
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
from benchmarks.b1k2026.simulation.official_replay import MODES as OFFICIAL_MODES, SMOKE
from benchmarks.b1k2026.simulation.official_stage_certify import MODES as OFFICIAL_CERT_MODES, CERTIFY, CALIBRATE

from benchmarks.b1k2026.simulation.door_tail_capture import MODE as DOOR_TAIL
from benchmarks.b1k2026.simulation.official_failure_trace import MODE as FAILURE_TRACE
from benchmarks.b1k2026.simulation.geometry_capture import MODES as GEOMETRY_MODES, MODE as GEOMETRY_CAPTURE, RECORDING as GEOMETRY_RECORDING
from benchmarks.b1k2026.simulation.spatial_capture import MODE as SPATIAL_CAPTURE

PAIRED_DOOR_SPEED = 'task40_paired_door_speed'
IN_SITU_HOLD = 'task40_in_situ_hold_v1'
EXPERT_DOOR_SE3 = 'task40_expert_door_se3'
EXPERT_SE3_CANDIDATE = 'task40_expert_se3_candidate'
EXPERT_RESTORE_MODES = (EXPERT_DOOR_SE3, EXPERT_SE3_CANDIDATE)
FAST_EVALUATOR_SOURCE = 'benchmarks/b1k2026/evaluation/fast_evaluator.py'
FRAME0_FULL = 'native_frame0_full_replay'
FRAME0_PREFIX = 'native_frame0_prefix_replay'
FRAME0_MODES = (FRAME0_FULL, FRAME0_PREFIX)


# Fixed adapters only; requests never choose an import path or callable.
_RESTORE_ADAPTERS = {
    EXPERT_SE3_CANDIDATE: ('expert_se3_candidate', 'run'),
    EXPERT_DOOR_SE3: ('expert_door_se3', 'run'),
    DOOR_TAIL: ('door_tail_capture', 'run'),
    PAIRED_DOOR_SPEED: ('paired_door_speed', 'run'),
    IN_SITU_HOLD: ('task40_in_situ_hold', 'run'),
    'p1_recovery': ('p1_recovery', 'run'),
    SPATIAL_CAPTURE: ('spatial_capture', 'run'),
    GEOMETRY_CAPTURE: ('geometry_capture', 'run'),
    GEOMETRY_RECORDING: ('geometry_capture', 'run_recording'),
    FAILURE_TRACE: ('official_failure_trace', 'run'),
    'native_stage_certification': ('stage_certify', 'run_certification'),
    FRAME0_FULL: ('restore_probe', 'run_native_frame0_replay'),
    FRAME0_PREFIX: ('restore_probe', 'run_native_frame0_replay'),
}


def _validate_frame0_capture_group(packet, row):
    if not isinstance(packet, dict) or packet.get('matched_group') != row.get('raw_group'):
        raise ValueError('official frame-0 capture group differs from audited raw group')


def run_native_frame0_replay(spec, output, write):
    """Replay the entire audited action sequence from the exact official frame-0 state."""
    import hashlib
    import h5py
    import shutil
    import omnigibson as og
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.simulation.official_replay import restore_bindings, pose_inventory, pose_errors
    from benchmarks.b1k2026.simulation.official_stage_store import OfficialSceneStore, FORMAT, state_fields
    from benchmarks.b1k2026.simulation.semantic_trace import physical_observation
    from benchmarks.b1k2026.simulation.stage_scene import load_raw_scene
    from benchmarks.b1k2026.simulation.stage_states import action_digest, compare_state

    row = spec['requests']['requests'][0]
    packet = spec.get('frame0_capture', {})
    _validate_frame0_capture_group(packet, row)
    candidate = packet.get('candidate', {})
    report_path = Path(candidate.get('path', '')).parent/'restore.official_state_capture.json'
    parent_path = report_path.parent/'restore.json'
    if (not isinstance(packet.get('report_sha256'), str) or report_path.is_symlink()
            or not report_path.is_file() or digest(report_path) != packet['report_sha256']
            or not isinstance(packet.get('parent_report_sha256'), str) or parent_path.is_symlink()
            or not parent_path.is_file() or digest(parent_path) != packet['parent_report_sha256']):
        raise ValueError('authenticated official frame-0 capture report changed')
    if candidate.get('request') != row or row.get('start_action_index') != 0:
        raise ValueError('authenticated frame-0 candidate/request mismatch')
    path = Path(candidate.get('path', ''))
    if path.is_symlink() or not path.is_file() or digest(path) != candidate.get('sha256'):
        raise ValueError('authenticated frame-0 snapshot changed')
    mode=spec.get('modes')
    if mode not in ([FRAME0_FULL],[FRAME0_PREFIX]):
        raise ValueError('exact frame-zero replay mode required')
    prefix=mode==[FRAME0_PREFIX]
    reference=None
    if prefix:
        from .restore_workbench import _frame0_contract_sha256
        limit=prefix_reference_limit(spec.get('max_actions'))
        # Check the same bytes used for decoding, after the earlier file
        # identity check, before importing any scene/stepping native physics.
        raw_report=report_path.read_bytes()
        if hashlib.sha256(raw_report).hexdigest()!=packet['report_sha256']:
            raise ValueError('authenticated official prefix reference changed')
        source_reference=json.loads(raw_report).get('frame0_prefix_reference')
        reference=validate_prefix_reference(source_reference,limit)
        if (packet.get('prefix_reference_sha256')!=_frame0_contract_sha256(source_reference)
                or packet.get('prefix_reference_rows')!=len(reference)
                or packet.get('full_source_action_sha256')!=source_reference["full_source_action_sha256"]
                or limit>row['end_action_index_exclusive']):
            raise ValueError('authenticated prefix reference identity or budget changed')
    else:
        limit=row['source_action_length']
    if spec.get('max_actions')!=limit:
        raise ValueError('frame-zero replay budget differs from authenticated source')
    env, robot, identity, actions, _ = load_raw_scene(
        row, spec['behavior_root'], spec['registry_sha256'], spec['behavior_revision'])
    with h5py.File(row['raw_path'], 'r') as h5:
        raw_config = json.loads(h5['data'].attrs['config'])
        demo = h5['data'][row['raw_group']]
        raw_action_shape = tuple(demo['action'].shape)
        robot_config = raw_config['robots'][0]
        controller_contract = dict(
            controller_config=robot_config['controller_config'],
            grasping_mode=robot_config['grasping_mode'],
            action_normalize=robot_config['action_normalize'],
            action_frequency=raw_config['env']['action_frequency'],
            rendering_frequency=raw_config['env']['rendering_frequency'])
    controller_config_sha256 = hashlib.sha256(json.dumps(controller_contract,
        sort_keys=True, separators=(',', ':'), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()
    if (raw_action_shape != (row['source_action_length'], 23) or
            tuple(actions.shape) != raw_action_shape or
            spec.get('max_actions') != limit or
            spec.get('seed') != 42 or
            spec.get('simulation_gpu_uuid') is None or
            controller_contract['action_frequency'] != 30 or
            controller_contract['rendering_frequency'] != 30 or
            controller_contract['action_normalize'] is not False or
            controller_contract['grasping_mode'] != 'assisted'):
        raise ValueError('raw frame-0 action/controller contract changed')
    source_action_sha=action_digest(actions)
    if prefix and (source_action_sha!=source_reference["full_source_action_sha256"]
                   or [a.detach().cpu().tolist() for a in actions[:limit]]!=source_reference["raw_actions"]):
        raise ValueError('actual raw HDF5 actions differ from authenticated prefix source')
    states = output.parent/'snapshots'
    states.mkdir(exist_ok=True)
    target = states/(candidate['sha256']+'.scene.json')
    if not target.exists():
        with path.open('rb') as source, target.open('xb') as dest:
            shutil.copyfileobj(source, dest)
    if target.is_symlink() or digest(target) != candidate['sha256']:
        raise ValueError('frame-0 snapshot copy digest mismatch')
    entry = dict(state_ref='native-state:'+candidate['sha256'],
        state_sha256=candidate['sha256'], snapshot_format=FORMAT, identity=identity,
        source=dict(row, source_action_sha256=source_action_sha),
        bindings=candidate['bindings'], pose_inventory=candidate['pose_inventory'],
        truth=candidate['truth'], restore_verified=False)
    store = OfficialSceneStore(states, og.sim, env, robot, identity)
    frame0_probe = store.probe_restore(entry, propagation_steps=4,
        roundtrip_atol=0.002, stability_atol=0.003)
    if not frame0_probe['roundtrip']['passed'] or not frame0_probe['stability']['passed']:
        raise ValueError('frame-0 snapshot native restore/stability failed')
    for system in tuple(env.scene.active_systems.values()):
        system.reset()
    og.sim.restore([str(target)])
    restore_bindings(env.scene, env.task, candidate['bindings'])
    if env.robots[0][0] is not robot:
        raise ValueError('frame-0 restore replaced evaluator robot handle')
    expected_state = state_fields(json.loads(target.read_text()), robot.name)
    saved = og.sim.save()
    if not saved or len(saved) != 1:
        raise ValueError('second frame-0 restore state readback unavailable')
    second_state = compare_state(expected_state,
        state_fields(json.loads(saved[0]), robot.name), atol=0.002)
    if not second_state['passed']:
        raise ValueError('second frame-0 restore controller/joint/system state mismatch')
    initial = physical_observation(env, 0)
    pose_error = pose_errors(candidate['pose_inventory'], pose_inventory(env.scene, robot))
    if (any(value > 0.002 for value in pose_error.values()) or
            any(initial['truth'].get(key) != candidate['truth'].get(key)
                for key in ('open','toggled_on','held','grasp_unknown')) or
            initial['truth'].get('grasp_unknown')):
        raise ValueError('frame-0 physical state readback mismatch')
    for _ in range(4):
        og.sim.step_physics()
    for obj in env.scene.objects:
        obj.clear_states_cache()
    propagated = physical_observation(env, 0)
    if propagated['truth'] != candidate['truth'] or propagated['truth'].get('grasp_unknown'):
        raise ValueError('frame-0 deferred spatial truth mismatch after native propagation')
    for system in tuple(env.scene.active_systems.values()):
        system.reset()
    og.sim.restore([str(target)])
    restore_bindings(env.scene, env.task, candidate['bindings'])
    if env.robots[0][0] is not robot:
        raise ValueError('final frame-0 restore replaced evaluator robot handle')
    saved = og.sim.save()
    if not saved or len(saved) != 1:
        raise ValueError('final frame-0 restore state readback unavailable')
    final_state = compare_state(expected_state,
        state_fields(json.loads(saved[0]), robot.name), atol=0.002)
    initial = physical_observation(env, 0)
    pose_error = pose_errors(candidate['pose_inventory'], pose_inventory(env.scene, robot))
    if (not final_state['passed'] or any(value > 0.002 for value in pose_error.values())
            or any(initial['truth'].get(key) != candidate['truth'].get(key)
                   for key in ('open','toggled_on','held','grasp_unknown'))
            or initial['truth'].get('grasp_unknown')):
        raise ValueError('final frame-0 restore changed exact replay starting state')
    report = dict(mode='native_frame0_full_replay', passed=False,
        execution_verified=False, frame0_equivalence_verified=True,
        physical_equivalence_verified=False,
        scene_protocol='task040-native-frame0-replay-v1',
        official_capture_job=packet['job_id'], official_capture_report_sha256=packet['report_sha256'],
        frame0_snapshot_sha256=candidate['sha256'], identity=identity,
        seed=spec['seed'], simulation_gpu_uuid=spec['simulation_gpu_uuid'],
        controller_config_sha256=controller_config_sha256,
        controller_config_source_sha256=row['raw_sha256'],
        source_sha256=spec['source_sha256'], source_episode_id=row['source_episode_id'],
        action_count=len(actions), replayed_actions=0, native_full_task_success=False,
        frame0_pose_errors=pose_error, frame0_truth=initial['truth'],
        frame0_second_restore_state_fields=second_state,
        frame0_second_restore_propagated_truth=propagated['truth'],
        frame0_final_restore_state_fields=final_state,
        frame0_restore_probe=frame0_probe, physical_trace={'0':initial})
    if prefix:
        return run_frame0_prefix(spec,output,write,report,env,robot,og.sim,actions,reference,
            raw_config=raw_config,action_sha256=entry['source']['source_action_sha256'])
    write(output, report)
    terminal = dict(terminated=False, truncated=False, action_index=None)
    for index, action in enumerate(actions, 1):
        _, _, terminated, truncated, _ = env.step(action)
        report['replayed_actions'] = index
        if (index == len(actions) or index == row['end_action_index_exclusive'] or
                bool(terminated[0] or truncated[0])):
            report['physical_trace'][str(index)] = physical_observation(env, index)
        terminal['terminated'] = bool(terminated[0])
        terminal['truncated'] = bool(truncated[0])
        if terminal['terminated'] or terminal['truncated']:
            terminal['action_index'] = index - 1
            report['terminated_at'] = index
            break
    report['native_full_task_success'] = bool(env.task.success[0])
    report.update(_frame0_replay_status(len(actions), report['replayed_actions'],
        terminal['terminated'], terminal['truncated'], report['native_full_task_success'],
        terminal['action_index']))
    report['passed'] = bool(report['frame0_equivalence_verified'] and report['passed'])
    write(output, report)
    return 0 if report['passed'] else 1



# Existing restore diagnostics: only the first navigation occurrence (8180).
PREFIX_MAX_TICKS = 780
PREFIX_SCHEMA = "task40-frame0-prefix-v1"


def prefix_reference_limit(value):
    if type(value) is not int or not 1 <= value <= PREFIX_MAX_TICKS:
        raise ValueError("explicit frame-zero prefix must be 1..780 actions")
    return value


def prefix_observation(env, tick):
    """Exact runtime-name canonicalized state, with optional actual world EEFs."""
    import math
    from benchmarks.b1k2026.evaluation.spatial_truth import robot_spatial, runtime_joint_names
    from workbench.artifacts.r1pro_control_pose import NAMES
    robot = env.robots[0][0]
    try:names=list(robot.dof_names_ordered)
    except (AttributeError,TypeError):names=runtime_joint_names(robot)
    if names is None or len(names) != len(NAMES) or set(names) != set(NAMES):
        raise ValueError("frame-zero prefix requires runtime R1Pro joint names")
    def read(getter):
        v = getter().detach().cpu().tolist()
        if len(v) != len(names) or not all(math.isfinite(x) for x in v):
            raise ValueError("invalid frame-zero prefix state")
        return [v[names.index(name)] for name in NAMES]
    spatial = robot_spatial(robot)
    if "robot_pose" not in spatial:
        raise ValueError("frame-zero prefix requires actual world base pose")
    return dict(tick=tick, nominal_control_time_s=tick/30.,
        robot_pose=spatial["robot_pose"], joint_positions=read(robot.get_joint_positions),
        joint_velocities=read(robot.get_joint_velocities), eef_poses=spatial.get("eef_poses",{}))


def validate_prefix_reference(value, limit):
    """Reject missing, reordered or fabricated reference rows before launch."""
    import math
    from workbench.artifacts.r1pro_control_pose import NAMES
    prefix_reference_limit(limit)
    def vec(v,n):
        return isinstance(v,list) and len(v)==n and all(type(x) in (int,float) and math.isfinite(x) for x in v)
    def pose(v):
        return (isinstance(v,dict) and vec(v.get("position"),3) and vec(v.get("quaternion"),4)
                and math.isclose(math.sqrt(sum(x*x for x in v["quaternion"])),1.,abs_tol=1e-3))
    rows=value.get("samples") if isinstance(value,dict) else None
    raw=value.get("raw_actions") if isinstance(value,dict) else None
    if (not isinstance(value,dict) or value.get("schema")!=PREFIX_SCHEMA
            or value.get("joint_names")!=list(NAMES) or value.get("control_hz")!=30
            or value.get("max_actions")!=limit or not isinstance(rows,list) or len(rows)!=limit+1
            or not isinstance(value.get("full_source_action_sha256"),str)
            or not re.fullmatch(r"[a-f0-9]{64}",value["full_source_action_sha256"])
            or not isinstance(raw,list) or len(raw)!=limit or not all(vec(a,23) for a in raw)):
        raise ValueError("exact dense official prefix reference required")
    for tick,row in enumerate(rows):
        if (not isinstance(row,dict) or type(row.get("tick")) is not int or row["tick"]!=tick
                or row.get("nominal_control_time_s")!=tick/30.
                or not pose(row.get("robot_pose")) or not vec(row.get("joint_positions"),28)
                or not vec(row.get("joint_velocities"),28) or not isinstance(row.get("eef_poses"),dict)
                or any(arm not in ("left","right") or not pose(v) for arm,v in row["eef_poses"].items())):
            raise ValueError("invalid official prefix state/tick")
    return rows


def prefix_deviation(reference, measured):
    """Position/orientation groups are separate (base pose is world, fingers metres)."""
    import math
    def yaw(q):
        x,y,z,w=q
        return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    r,a=reference["robot_pose"],measured["robot_pose"]
    d=yaw(a["quaternion"])-yaw(r["quaternion"])
    q=[abs(x-y) for x,y in zip(reference["joint_positions"],measured["joint_positions"])]
    return dict(base_xy_m=math.dist(r["position"][:2],a["position"][:2]),
        base_yaw_rad=abs(math.atan2(math.sin(d),math.cos(d))),
        torso_arm_max_rad=max(q[6:24]),finger_max_m=max(q[24:28]))


def prefix_summary(rows, limit):
    """First observed threshold crossing; not the physical cause, not a score."""
    gates=dict(base_xy_m=.002,base_yaw_rad=.002,torso_arm_max_rad=.002,finger_max_m=.002)
    first={k:next((r["tick"] for r in rows if r["deviation"][k]>v),None)
           for k,v in gates.items()}
    peaks={k:max((r["deviation"][k] for r in rows),default=None) for k in gates}
    hit=min((v for v in first.values() if v is not None),default=None)
    sample=next((r for r in rows if r["tick"]==hit),None)
    from workbench.artifacts.r1pro_control_pose import NAMES
    return dict(schema=PREFIX_SCHEMA,max_actions=limit,observed_rows=len(rows),thresholds=gates,
        joint_names=list(NAMES),action_layout="base body velocity xy/yaw, torso4, left arm7, left grip, right arm7, right grip",
        first_threshold_crossing_tick=first,first_any_crossing_tick=hit,
        first_crossing_deviation=sample["deviation"] if sample else None,peaks=peaks,
        note="recorded expert playback state versus native free dynamics, exact nominal control tick; tick 0 crossing is an initial-state difference; later crossings are not causal attribution or task success",
        target_tcp_status="unavailable: raw base velocity/position targets do not certify a world TCP target; only measured native EEF poses are recorded")


def verified_prefix_rows(child,spec):
    """Only an exact completed paired trace may be published as a measurement."""
    from .restore_workbench import _frame0_contract_sha256
    from workbench.artifacts.r1pro_control_pose import NAMES
    limit=prefix_reference_limit(spec["max_actions"]);rows=child.get("prefix_rows")
    if not isinstance(rows,list) or len(rows)!=limit+1 or not all(isinstance(r,dict) for r in rows):
        return False
    def packet(key):
        return dict(schema=PREFIX_SCHEMA,joint_names=list(NAMES),control_hz=30,
                    max_actions=limit,samples=[r.get(key) for r in rows],
                    raw_actions=[r.get("raw_action") for r in rows[1:]],
                    full_source_action_sha256=child.get("full_source_action_sha256"))
    try:
        if child.get("full_source_action_sha256")!=spec["frame0_capture"]["full_source_action_sha256"]:
            return False
        reference=packet("expert")
        validate_prefix_reference(reference,limit);validate_prefix_reference(packet("native"),limit)
        if _frame0_contract_sha256(reference)!=spec["frame0_capture"]["prefix_reference_sha256"]:return False
        for t,r in enumerate(rows):
            command=r.get("raw_action")
            if (type(r.get("tick")) is not int or r["tick"]!=t
                    or r.get("raw_action_index")!=(t-1 if t else None)
                    or (command is not None if not t else not isinstance(command,list) or len(command)!=23
                        or any(type(x) not in (int,float) or not math.isfinite(x) for x in command))
                    or type(r.get("native_terminated")) is not bool or type(r.get("native_truncated")) is not bool
                    or (t<limit and (r["native_terminated"] or r["native_truncated"]))
                    or prefix_deviation(r["expert"],r["native"])!=r.get("deviation")):return False
        return prefix_summary(rows,limit)==child.get("prefix_summary")
    except (TypeError,KeyError,ValueError):return False


def prefix_source_actions(row,limit):
    """Read exact original HDF5 input once, bind full tensor dtype/shape/content."""
    import h5py
    import torch
    from benchmarks.b1k2026.data.manifest import digest
    from .stage_states import action_digest
    prefix_reference_limit(limit)
    if digest(row["raw_path"])!=row["raw_sha256"]:
        raise ValueError("authenticated raw prefix HDF5 changed")
    with h5py.File(row["raw_path"],"r") as h5:
        actions=torch.as_tensor(h5["data"][row["raw_group"]]["action"][:])
    if digest(row["raw_path"])!=row["raw_sha256"]:
        raise ValueError("authenticated raw prefix HDF5 changed while reading")
    if tuple(actions.shape)!=(row["source_action_length"],23):
        raise ValueError("unexpected raw prefix action tensor shape")
    return action_digest(actions),actions[:limit].detach().cpu().tolist()


def run_frame0_prefix_capture(spec,output,write):
    """Official before-action replay reference only; do not change the certified adapter."""
    import omnigibson as og
    from omnigibson.macros import gm
    from .official_raw import matching_group
    from .official_replay import (CAPTURE,EndProbe,callback_boundary,official_scene_spec,
        create_official_playback,scene_bindings,pose_inventory)
    from .semantic_trace import physical_observation
    from benchmarks.b1k2026.data.manifest import digest
    from workbench.artifacts.r1pro_control_pose import NAMES
    limit=prefix_reference_limit(spec.get("max_actions"))
    row=spec["requests"]["requests"][0]
    if (spec.get("modes")!=[CAPTURE] or spec.get("frame0_prefix_reference") is not True
            or row.get("source_episode_id")!=8180 or row.get("start_action_index")!=0
            or limit>row["end_action_index_exclusive"]):
        raise ValueError("exact official frame-zero reference capture required")
    raw=spec["official_source"]["path"]
    group=matching_group(raw,row["raw_path"],row["raw_group"])
    scene=official_scene_spec(spec["behavior_root"],40)
    gm.ENABLE_TRANSITION_RULES=False
    gm.VISUAL_ONLY=False
    target=output.parent/"official-playback-frame0-prefix.hdf5"
    if target.exists():raise ValueError("fresh official prefix output required")
    source_action_sha,raw_actions=prefix_source_actions(row,limit)
    reference=dict(schema=PREFIX_SCHEMA,joint_names=list(NAMES),control_hz=30,
                   max_actions=limit,samples=[],raw_actions=raw_actions,full_source_action_sha256=source_action_sha)
    report=dict(mode=CAPTURE,passed=False,execution_verified=False,physical_equivalence_verified=False,
        official_source=spec["official_source"],matched_group=group,source_episode_id=8180,
        registry_sha256=spec["registry_sha256"],source_sha256=spec["source_sha256"],
        upstream_script_sha256=scene["upstream_script_sha256"],full_scene_sha256=scene["full_scene_sha256"],
        room_instances=scene["load_room_instances"],include_contacts=True,include_robot_control=True,
        observation_profile="proprio_only_no_image_export",frames={},snapshots={},
        frame0_prefix_reference=reference,official_task_score=False,research_denominator_eligible=False)
    write(output,report)
    env=create_official_playback(scene,raw_path=raw,output_path=target,
        rgb=False,dynamic=True,render_iterations=0)
    count=0
    def callback():
        nonlocal count
        frame,phase=callback_boundary(count,env.current_episode_step_count)
        count+=1
        if phase!="before_action":return
        reference["samples"].append(prefix_observation(env,frame))
        if frame==0:
            state=physical_observation(env,0)
            report["frames"]["0"]=state
            robot=env.robots[0][0]
            path=output.parent/"candidate-skill_0.scene.json"
            if path.exists():raise ValueError("fresh frame-zero snapshot required")
            og.sim.save(json_paths=[str(path)])
            if not path.is_file() or path.is_symlink():raise ValueError("official frame-zero snapshot missing")
            report["snapshots"]["skill_0"]=dict(request=row,path=path.name,sha256=digest(path),
                bindings=scene_bindings(env.scene,env.task),pose_inventory=pose_inventory(env.scene,robot),
                truth=state["truth"],restore_verified=False)
            write(output,report)
        # Do not put the navigation goal into ordinary frames or create any
        # other stage snapshots: this capture cannot enter the stage catalog.
        if frame==limit:raise EndProbe()
    try:env.playback_episode(episode_id=int(group.split("_")[1]),record_data=False,
                            post_state_update_callback=callback)
    except EndProbe:pass
    validate_prefix_reference(reference,limit)
    report.update(passed=True,callback_count=count,last_frame_loaded=limit,
        reason="exact dense official playback reference and frame-zero candidate only; no stage goal, no physical execution certification")
    write(output,report)
    return 0

def prefix_native_physics(env, robot, sim, raw_config):
    """Reuse the original load readback at this exact restored scene; no mass changes."""
    from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS
    from .task40_load_readback import runtime_scene_receipt, gravity_readback, controller_packet
    result=dict(status="partial",raw_environment_frequencies={
        k:raw_config.get("env",{}).get(k) for k in
        ("physics_frequency","action_frequency","rendering_frequency")})
    def read_drives():
        packet=controller_packet(robot)
        return dict(names=packet["names"],groups={k:{field:g[field] for field in
            ("action","dofs","mode","isaac_kp","isaac_kd")} for k,g in packet["groups"].items()})
    for key,getter in (
        ("native_step_dt_s",lambda:sim.get_sim_step_dt()),
        ("native_physics_dt_s",lambda:sim.get_physics_dt()),
        ("runtime_scene",lambda:runtime_scene_receipt(sim,robot,env.scene.object_registry("name",OBJECTS["bag"]))),
        ("gravity_world_m_s2",lambda:gravity_readback(sim)),
        ("drive_layout",read_drives)):
        try:result[key]=getter()
        except (AttributeError,TypeError,ValueError,KeyError,RuntimeError,ImportError) as exc:
            result.setdefault("unavailable",{})[key]=type(exc).__name__
    if not result.get("unavailable"):result["status"]="observed"
    result["note"]="actual native readback at restored frame zero, not proof of original acquisition physics; all other rigid/collision attributes remain unknown"
    return result


def run_frame0_prefix(spec,output,write,report,env,robot,sim,actions,reference,*,raw_config,action_sha256):
    """Compare original raw input to exact recorded before-action state and the native successor."""
    limit=prefix_reference_limit(spec["max_actions"])
    report.update(mode=FRAME0_PREFIX,scene_protocol="task040-native-frame0-prefix-v1",
        official_task_score=False,research_denominator_eligible=False,
        model_invoked=False,physical_equivalence_verified=False,execution_verified=False,
        prefix_reference_sha256=spec["frame0_capture"]["prefix_reference_sha256"],
        full_source_action_sha256=action_sha256,
        prefix_physics_readback=prefix_native_physics(env,robot,sim,raw_config),prefix_rows=[])
    def record(tick,command,terminated=False,truncated=False):
        measured=prefix_observation(env,tick)
        expected=reference[tick]
        row=dict(tick=tick,raw_action_index=tick-1 if tick else None,raw_action=command,
            expert=expected,native=measured,deviation=prefix_deviation(expected,measured),
            native_terminated=terminated,native_truncated=truncated)
        report["prefix_rows"].append(row)
        return row
    def persist():
        report["prefix_summary"]=prefix_summary(report["prefix_rows"],limit)
        write(output,report)
    record(0,None)
    persist()
    for index, action in enumerate(actions[:limit],1):
        # Raw action is the input presented to the native env.step, not an
        # inferred actuator target or a synthetic model prediction.
        command=action.detach().cpu().tolist()
        _, _, terminated, truncated, _ = env.step(action)
        stopped,cut=bool(terminated[0]),bool(truncated[0])
        report["replayed_actions"]=index
        record(index,command,stopped,cut)
        if index%30==0 or stopped or cut:
            persist()
        if stopped or cut:break
    report.update(prefix_complete=report["replayed_actions"]==limit,
        native_terminated=stopped,native_truncated=cut,raw_demo_exhausted=False,
        native_full_task_success=None,replay_complete=False)
    report["passed"]=bool(report["prefix_complete"] and not cut)
    persist()
    return 0 if report["passed"] else 1


def restore_adapter(mode, spec):
    route = _RESTORE_ADAPTERS.get(mode)
    args = ()
    if mode=='official_state_capture' and spec.get('frame0_prefix_reference') is True:
        route=('restore_probe','run_frame0_prefix_capture')
    elif mode in OFFICIAL_CERT_MODES:
        route, args = ('official_stage_certify', 'run'), (mode,)
    elif mode in OFFICIAL_MODES:
        if spec.get('local_exact_boundaries'):
            route = ('heldout_exact', 'capture')
        elif mode == SMOKE:
            route = ('official_replay', 'run_smoke')
        else:
            route, args = ('official_replay', 'run_replay'), (mode,)
    if route:
        module, function = route
        return getattr(import_module('benchmarks.b1k2026.simulation.' + module), function), args


def write(path, result):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    temporary.replace(path)


def _expert_count(value, limit):
    return type(value) is int and 0 <= value <= limit


def _expert_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _expert_num(value):
    return type(value) in (int, float) and -100. <= value <= 100. and math.isfinite(value)


def _expert_bool(value):
    return type(value) is bool


def _frame0_replay_status(action_count, replayed_actions, terminated, truncated,
                          task_success, termination_action_index):
    raw_demo_exhausted = replayed_actions == action_count
    replay_complete = bool(raw_demo_exhausted or
        (terminated and not truncated and task_success))
    return dict(raw_demo_exhausted=raw_demo_exhausted,
        replay_complete=replay_complete,
        passed=bool(replay_complete and task_success and not truncated),
        native_terminated=bool(terminated), native_truncated=bool(truncated),
        termination_action_index=termination_action_index)


def _expert_fields(value, **checks):
    if not isinstance(value, dict):
        return {}
    return {key: value[key] for key, check in checks.items() if key in value and check(value[key])}


def _read_expert_report(path):
    try:
        if path.is_symlink():
            return {}
        with path.open('rb') as stream:
            blob = stream.read(32769)
        if len(blob) <= 32768:
            value = json.loads(blob)
            if isinstance(value, dict):
                return value
    except (OSError, ValueError, UnicodeError):
        pass
    return {}


def _wait_expert(native, target, timeout):
    deadline, last = time.monotonic() + timeout, 0

    def publish():
        nonlocal last
        step = _read_expert_report(target).get('control_steps')
        if _expert_count(step, 429) and step > last:
            print(json.dumps(dict(step=step, phase='expert_replay')), flush=True)
            last = step

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(EXPERT_DOOR_SE3, timeout)
        try:
            code = native.wait(timeout=min(3., remaining))
        except subprocess.TimeoutExpired:
            publish()
            continue
        publish()
        return code


def _summarize_expert(child):
    tick = lambda v: _expert_count(v, 428)
    nullable_tick = lambda v: v is None or tick(v)
    modes = ('se2_legacy_axes', 'se2_fixed_eef_axes', 'se3_fixed_eef_axes')
    phases = ('scene_loading', 'expert_restore', 'expert_replay', 'complete')
    job_id = lambda v: isinstance(v, str) and re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}', v)
    picked = _expert_fields(child, phase=lambda v: v in phases,
        actual_physics=_expert_bool, control_steps=lambda v: _expert_count(v, 429),
        state_count=lambda v: _expert_count(v, 430), frame_interval=lambda v: v == [780, 1209],
        snapshot_sha256=_expert_sha, reference_sha256=_expert_sha,
        readback_stream_sha256=_expert_sha, raw_trace_retained=_expert_bool,
        urdf_sha256=_expert_sha, coordinate_both_hands_gate=_expert_bool)
    picked['reference'] = _expert_fields(child.get('reference'),
        old_tcp_sha256=_expert_sha, new_tcp_sha256=_expert_sha, byte_equal_to_old_430_tcp=_expert_bool,
        same_registered_sources=_expert_bool, initial_door_angle_rad=_expert_num,
        terminal_door_angle_rad=_expert_num, terminal_15_tick_hold=_expert_bool,
        all_door_link_reads_known=_expert_bool, original_contact_and_hold_gate=_expert_bool,
        first_right_finger_door_link_closed_command_tick=nullable_tick, first_goal_angle_tick=nullable_tick)
    picked['source_identity'] = _expert_fields(child.get('source_identity'),
        episode=lambda v: v == 8180, split=lambda v: v == 'validation', seed=lambda v: v == 42,
        capture_job=job_id, expert_certificate_job=job_id, expert_certificate_sha256=_expert_sha,
        original_native_expert_job=job_id, original_native_expert_sha256=_expert_sha,
        historical_certificate_provenance_only=_expert_bool,
        raw_sha256=_expert_sha, original_full_action_sha256=_expert_sha, action_slice_sha256=_expert_sha,
        controller_sha256=_expert_sha, scene_sha256=_expert_sha, registry_sha256=_expert_sha,
        runtime_usd_sha256=_expert_sha, runtime_identity_matches_certification=_expert_bool,
        digest_bound_to_official_certification=_expert_bool, control_hz=lambda v: v == 30,
        physics_hz=lambda v: v == 120,
        behavior_revision=lambda v: isinstance(v, str) and re.fullmatch(r'[0-9a-f]{40}', v))
    picked['restore'] = _expert_fields(child.get('restore'), roundtrip=_expert_bool,
        stability=_expert_bool, propagation_steps=lambda v: _expert_count(v, 500),
        roundtrip_atol=_expert_num, stability_atol=_expert_num)
    raw_coord = child.get('coordinate_comparison')
    coords = {}
    if isinstance(raw_coord, dict):
        for mode in modes:
            data = raw_coord.get(mode)
            if not isinstance(data, dict):
                continue
            result = _expert_fields(data, both_hands_pass=_expert_bool)
            for arm in ('left', 'right'):
                values = data.get(arm)
                stats = _expert_fields(values, full_peak_position_m=_expert_num,
                    full_peak_position_tick=tick, full_peak_orientation_rad=_expert_num,
                    full_peak_orientation_tick=tick, full_p95_position_m=_expert_num,
                    full_p95_orientation_rad=_expert_num, restored_position_m=_expert_num,
                    restored_orientation_rad=_expert_num, passes_unchanged_gate=_expert_bool)
                if isinstance(values, dict):
                    stats['fixed_old_pull_window'] = _expert_fields(values.get('fixed_old_pull_window'),
                        action_ticks=lambda v: v == [197, 395],
                        peak_position_m=_expert_num, peak_orientation_rad=_expert_num)
                result[arm] = stats
            coords[mode] = result
    picked['coordinate_comparison'] = coords
    return picked


def _summarize_candidate(value, positive, runtime_unavailable=False):
    # Only bounded summary values. A CPU result cannot release a physical job.
    def safe(state, attempted=False, solver_attempts=0, decision=None):
        return dict(state=state, attempted=attempted, solver_attempts=solver_attempts,
                    solver_decision=decision, authorize_simulation_followup=False,
                    physical_pair_released=False, collision_evidence=False)

    unavailable = ('dependencies_unavailable', 'cpu_dependencies_unavailable')
    if runtime_unavailable:
        return safe('dependencies_unavailable')
    rejected = ('baseline_rejected','budget_rejected','spline_rejected','ik_rejected',
                'pose_rejected','rate_rejected','screen_rejected')
    states = (*rejected, *unavailable, 'input_rejected', 'kinematic_candidate_only',
              'candidate_analysis_error', 'not_attempted_positive_control')
    if not isinstance(value, dict) or value.get('state') not in states:
        return safe('candidate_analysis_error')
    state, attempted, calls = (value.get(k) for k in ('state','attempted','solver_attempts'))
    if (type(attempted) is not bool or type(calls) is not int or calls not in (0, 1)
            or calls != int(attempted)
            or value.get('authorize_simulation_followup') is not False
            or value.get('physical_pair_released') is not False
            or value.get('collision_evidence', False) is not False):
        return safe('candidate_analysis_error')
    if not positive:
        if state == 'not_attempted_positive_control' and calls == 0:
            return safe(state, decision='not_run_positive_gate')
        return safe('candidate_analysis_error')
    reasons = (
        'registered_numeric_runtime_missing','shape_or_nonfinite','quaternion_norm','frozen_window_or_samples',
        'missing_or_reordered_state','gripper_preframe','gripper_command_range','degenerate_base_yaw',
        'incorrect_ratings','invalid_joint_bounds','measured_joint_limits','fk_model_shape','fk_nonfinite',
        'nonpositive_measured_speed_reference','frozen_yaw_exceeds_cap','net_endpoint_budget_empty',
        'single_eight_knot_family_infeasible','invalid_or_zero_bounded_lateral_curve','joint_solve_rank',
        'joint_solve_nonfinite','bounded_continuation_pose_fail','endpoint_yaw_or_joint_envelope',
        'nonlinear_two_hand_gate_failed','required_reduction_or_full_rate_bound','no_worsening_gate',
        'physical_contact_clearance_unverified','measured_se3_does_not_reproduce_two_hands','malformed_numeric_inputs','ik_rotation_chart','fixed_spline_feasibility_unresolved','numeric_linear_algebra_unresolved',
    )
    reason = value.get('reason')
    reason = reason if reason in reasons else None
    if reason in ('joint_solve_rank','joint_solve_nonfinite'):
        state = 'candidate_analysis_error'
    numerical_error = state in (*unavailable,'candidate_analysis_error','input_rejected')
    if numerical_error:
        decision = None
    elif calls == 1 and state in (*rejected,'kinematic_candidate_only'):
        decision = 'screen_rejected' if state in rejected else 'kinematic_candidate_only'
    else:
        return safe('candidate_analysis_error')
    count = lambda v: _expert_count(v, 430)
    rate = lambda v: _expert_num(v) and v >= 0.
    lateral = lambda v: rate(v) and v <= .08
    interval = lambda v: isinstance(v, list) and len(v) == 2 and all(_expert_num(u) for u in v)
    empty = lambda v: count(v) or (isinstance(v, list) and len(v) <= 16 and all(count(n) for n in v))
    arm = dict(peak_position_m=rate, peak_position_state=count, peak_orientation_rad=rate,
               peak_orientation_state=count)
    output = safe(state, attempted, calls, decision)
    if reason:
        output['reason'] = reason
    if not numerical_error:
        output.update(_expert_fields(value, candidate_sha256=_expert_sha, max_lateral_m=lateral))
    if state == 'kinematic_candidate_only' and (
        not _expert_sha(output.get('candidate_sha256')) or not lateral(output.get('max_lateral_m'))
    ):
        return safe('candidate_analysis_error', attempted, calls)
    if state != 'kinematic_candidate_only':
        output.pop('candidate_sha256', None)
    output.update(inputs=_expert_fields(value.get('inputs'), samples=lambda v: type(v) is int and v == 430,
                  actions=lambda v: type(v) is int and v == 429,
                  scoring_action_window=lambda v: v == [197,395], fixed_state_endpoints=lambda v: v == [167,425]),
                  required=_expert_fields(value.get('required'), max_rated_21=rate,
                                          old_absolute_cap=rate, new_relative_cap=rate),
                  net=_expert_fields(value.get('net'), possible=_expert_bool, interval_m=interval,
                      empty_actions=empty, first_blocked_action=lambda v: v is None or count(v)))
    for key in (('coordinate_baseline',) if numerical_error else ('coordinate_baseline','candidate_pose')):
        section = value.get(key)
        if isinstance(section, dict):
            output[key] = {side: _expert_fields(section.get(side), **arm) for side in ('left','right')}
    joints = tuple(f'torso_joint{i}' for i in range(1,5)) + tuple(
        f'{side}_arm_joint{i}' for side in ('left','right') for i in range(1,8))
    channels = ('body_vx','body_vy','body_wz',*joints)
    groups = dict(peak21=rate, p95_21=rate, peak18=rate, p95_18=rate,
                  peak21_channel=lambda v: v in channels, peak21_action=count,
                  peak18_channel=lambda v: v in joints, peak18_action=count)
    for key in (('baseline_fd','baseline_native') if numerical_error else ('baseline_fd','baseline_native','candidate_fd')):
        section = value.get(key)
        if isinstance(section, dict):
            output[key] = {span: _expert_fields(section.get(span), **groups) for span in ('pull','outside','full')}
    return output


def _expert_complete(child, summary, spec):
    ref = summary['reference']
    source = summary['source_identity']
    runtime = spec.get('expert_runtime_identity') or {}
    requests = spec.get('requests', {}).get('requests', [])
    new, old = ref.get('new_tcp_sha256'), ref.get('old_tcp_sha256')
    raw = requests[0].get('raw_sha256') if len(requests) == 1 else None
    certificate = spec.get('certificate') or {}
    capture = certificate.get('job')
    coord = summary.get('coordinate_comparison') or {}
    coordinate_methods = ('se2_legacy_axes','se2_fixed_eef_axes','se3_fixed_eef_axes')
    has_coordinate_evidence = all(isinstance(coord.get(m),dict)
        and type(coord[m].get('both_hands_pass')) is bool
        and all(type((coord[m].get(side) or {}).get('passes_unchanged_gate')) is bool
                and all(k in coord[m][side] for k in ('full_peak_position_m', 'full_peak_orientation_rad'))
                for side in ('left','right')) for m in coordinate_methods)
    def arm_matches(r):
        p,a = r['full_peak_position_m'],r['full_peak_orientation_rad']
        return 0. <= p and 0. <= a and r['passes_unchanged_gate'] is (p<=.015 and a<=.08)
    consistent_coordinates = has_coordinate_evidence and all(
        all(arm_matches(coord[m][side]) for side in ('left','right'))
        and coord[m]['both_hands_pass'] is all(coord[m][side]['passes_unchanged_gate'] for side in ('left','right'))
        for m in coordinate_methods)
    return (child.get('engineering_complete') is True and summary.get('actual_physics') is True
            and summary.get('phase') == 'complete' and consistent_coordinates
            and summary.get('coordinate_both_hands_gate') is coord['se3_fixed_eef_axes']['both_hands_pass']
            and summary.get('control_steps') == spec.get('max_actions') == 429
            and summary.get('state_count') == 430
            and summary.get('raw_trace_retained') is False and _expert_sha(summary.get('readback_stream_sha256'))
            and summary.get('frame_interval') == spec.get('frame_interval') == [780, 1209]
            and old is not None and new is not None
            and ref.get('byte_equal_to_old_430_tcp') is (new == old)
            and summary.get('reference_sha256') == spec.get('reference_sha256') == old
            and _expert_sha(spec.get('snapshot_sha256'))
            and summary.get('snapshot_sha256') == spec['snapshot_sha256']
            and ref.get('same_registered_sources') is True
            and summary['restore'].get('roundtrip') is True and summary['restore'].get('stability') is True
            and source.get('episode') == 8180 and source.get('split') == 'validation'
            and source.get('seed') == 42 and source.get('control_hz') == 30 and source.get('physics_hz') == 120
            and capture is not None and source.get('capture_job') == capture
            and source.get('digest_bound_to_official_certification') is True
            and source.get('historical_certificate_provenance_only') is True
            and source.get('original_native_expert_job') == certificate.get('original_native_expert_job') == '20261219-232653-c8aee1a3'
            and _expert_sha(certificate.get('original_native_expert_sha256'))
            and source.get('original_native_expert_sha256') == certificate['original_native_expert_sha256']
            and source.get('runtime_identity_matches_certification') is True
            and isinstance(runtime, dict) and all(_expert_sha(runtime.get(k)) and source.get(k) == runtime[k]
                                                 for k in ('scene_sha256','controller_sha256'))
            and _expert_sha(raw) and source.get('raw_sha256') == raw
            and all(_expert_sha(spec.get(sk)) and source.get(rk) == spec[sk]
                    for rk, sk in (('expert_certificate_sha256', 'expert_certificate_sha256'),
                                   ('original_full_action_sha256', 'expert_action_sha256'),
                                   ('registry_sha256', 'registry_sha256')))
            and source.get('behavior_revision') is not None
            and source['behavior_revision'] == spec.get('behavior_revision'))


def worker(spec, output, native_mode):
    finish_performance_readback = None
    if native_mode in FRAME0_MODES or (native_mode=='official_state_capture' and spec.get('frame0_prefix_reference') is True):
        from benchmarks.b1k2026.simulation.restore_workbench import _frame0_contract_sha256
        from benchmarks.b1k2026.simulation.single_arm_pilot import gpu_available
        frozen = dict(spec)
        contract_sha256 = frozen.pop('frame0_contract_sha256', None)
        if (spec.get('seed') != 42 or not isinstance(contract_sha256, str)
                or _frame0_contract_sha256(frozen) != contract_sha256):
            raise ValueError('frame-0 frozen prepare/start contract changed')
        device, gpu_uuid = gpu_available(spec['gpu'], allow_shared=False)
        if gpu_uuid != spec.get('simulation_gpu_uuid') or device.get('free_mb', 0) < 16000:
            raise ValueError('frame-0 simulator GPU is busy, changed or below free-memory floor')
    if 'isaac_performance_profile' in spec:
        from benchmarks.b1k2026.data.manifest import digest

        source = FAST_EVALUATOR_SOURCE
        expected = spec['source_sha256'].get(source)
        if native_mode != 'p1_recovery' or not expected or digest(ROOT / source) != expected:
            raise ValueError('Isaac performance profile requires a source-bound P1 native worker')
        from benchmarks.b1k2026.evaluation import evaluator, fast_evaluator

        profile = spec['isaac_performance_profile']
        if profile not in fast_evaluator.PROFILES[1:]:
            raise ValueError('unknown P1 Isaac performance profile')
        finish_performance_readback = fast_evaluator.install_performance_profile(evaluator, profile)
    from benchmarks.b1k2026.evaluation.evaluator import (
        preload_cffi, preload_numba, preload_transport, configure_simulation_app)
    report = dict(protocol=spec['protocol'], source_sha256=spec['source_sha256'],
                  registry_sha256=spec['registry_sha256'], episode=spec['requests']['requests'][0]['source_episode_id'],
                  behavior_revision=spec['behavior_revision'], passed=False,
                  execution_verified=False, attempts=[])
    write(output, report)
    if native_mode == EXPERT_SE3_CANDIDATE:
        try:
            from benchmarks.b1k2026.simulation.expert_se3_candidate_screen import ensure_cpu_ready
            if ensure_cpu_ready() is not True:
                raise RuntimeError('numeric runtime unavailable')
        except (ImportError,OSError,ValueError,TypeError,RuntimeError,ArithmeticError):
            report.update(phase='candidate_runtime_unavailable',control_steps=0,state_count=0,
                          candidate_screen=dict(state='dependencies_unavailable',attempted=False,solver_attempts=0,
                             authorize_simulation_followup=False,physical_pair_released=False,collision_evidence=False),
                          error_code='expert_native_numeric_unavailable')
            write(output,report)
            return 1
    try:
        preload_cffi()
        preload_numba()
        preload_transport()
        configure_simulation_app(output.parent)
        if native_mode in FRAME0_MODES or (native_mode=='official_state_capture' and spec.get('frame0_prefix_reference') is True):
            from omnigibson.eval.utils.eval_utils import seed_everything
            seed_everything(spec['seed'])
        import h5py
        import torch
        import omnigibson as og
        from omnigibson.macros import gm
        gm.HEADLESS = True
        gm.USE_GPU_DYNAMICS = False  # same pinned native evaluator setting
        gm.ENABLE_TRANSITION_RULES = True
        routed = restore_adapter(native_mode, spec)
        if routed is not None:
            run, extra = routed
            result = run(spec, output, write, *extra)
            if finish_performance_readback is not None:
                finish_performance_readback()
            report = (_read_expert_report(output) if native_mode == EXPERT_SE3_CANDIDATE
                      else json.loads(output.read_text()))
            return result
        row = spec['requests']['requests'][0]
        with h5py.File(row['raw_path'], 'r') as h5:
            config = json.loads(h5['data'].attrs['config'])
            scene = json.loads(h5['data'].attrs['scene_file'])
            demo = h5['data'][row['raw_group']]
            sizes = demo['state_size'][:]
            states = demo['state'][:2]
            actions = torch.as_tensor(demo['action'][:spec['max_actions']])
        # Same scene-file restoration convention as native DataPlaybackWrapper,
        # retaining original physics/action frequencies and robot controllers.
        config['scene']['scene_file'] = scene
        config['objects'] = []
        config['env']['automatic_reset'] = False
        if config['task']['type'] == 'BehaviorTask':
            config['task']['online_object_sampling'] = False
            config['task']['use_presampled_robot_pose'] = False
        for mode in (native_mode,):
            attempt = dict(mode=mode, scene_loaded=False, replayed_actions=0,
                           initial_state_verified=False, frame_convention_verified=False)
            report['attempts'].append(attempt)
            write(output, report)
            try:
                env = og.Environment(configs=copy.deepcopy(config))
                attempt['scene_loaded'] = True
                if mode == 'legacy_initial_state':
                    expected = torch.as_tensor(states[0, :int(sizes[0])], device=og.sim.device)
                    og.sim.load_state(expected, serialized=True)
                    actual = og.sim.dump_state(serialized=True)
                    attempt['serialized_roundtrip_shape'] = list(actual.shape)
                    attempt['initial_state_verified'] = bool(torch.equal(expected, actual))
                else:
                    # The recorded nonserialized scene is the only fallback.
                    # Do not inject the incompatible serialized vector per tick.
                    attempt['initial_state_verified'] = False
                from benchmarks.b1k2026.simulation.semantic_trace import boundary_frames, physical_observation
                boundaries = boundary_frames(spec['requests']['requests'], len(actions))
                attempt['physical_trace'] = []
                def sample(frame):
                    try:
                        attempt['physical_trace'].append(physical_observation(env, frame))
                    except Exception as exc:
                        attempt['physical_trace'].append(dict(frame=frame, error=str(exc)))
                    write(output, report)
                sample(0)
                for action in actions:
                    _, _, terminated, truncated, info = env.step(action=action)
                    attempt['replayed_actions'] += 1
                    cursor = attempt['replayed_actions']
                    if cursor in boundaries or bool(terminated[0]) or bool(truncated[0]):
                        sample(cursor)
                    if bool(terminated[0]) or bool(truncated[0]):
                        attempt['native_done_info'] = str(info[0].get('done', {}))
                        attempt['native_episode_terminated'] = bool(terminated[0])
                        attempt['native_episode_truncated'] = bool(truncated[0])
                        break
                attempt['outcome'] = 'replayed_without_certification'
                # No invented tolerances, navigation target or implicit schema
                # migration. Record the first physical successor comparison.
                actual = og.sim.dump_state(serialized=True).detach().cpu()
                cursor = attempt['replayed_actions']
                with h5py.File(row['raw_path'], 'r') as h5:
                    demo = h5['data'][row['raw_group']]
                    expected = torch.as_tensor(demo['state'][cursor, :int(sizes[cursor])])
                attempt['recorded_comparison_frame'] = cursor
                attempt['recorded_successor_size'] = len(expected)
                attempt['native_state_size'] = len(actual)
                if len(actions) == 1 and actual.shape == expected.shape:
                    attempt['successor_exact'] = bool(torch.equal(expected, actual))
                    attempt['successor_max_abs_error'] = float((expected-actual).abs().max())
            except Exception as exc:
                attempt.update(outcome='failed', exception_type=type(exc).__name__,
                               error=str(exc), traceback=traceback.format_exc())
            finally:
                write(output, report)
        report['reason'] = 'physical restore/frame convention/stage remainder certification still required'
    except Exception as exc:
        # Preserve partial official replay evidence rather than overwriting it
        # with the empty outer report on a mid-trajectory schema failure.
        if native_mode in (*OFFICIAL_MODES,*OFFICIAL_CERT_MODES,FAILURE_TRACE,*GEOMETRY_MODES,SPATIAL_CAPTURE,DOOR_TAIL,'p1_recovery',PAIRED_DOOR_SPEED,IN_SITU_HOLD,*EXPERT_RESTORE_MODES,*FRAME0_MODES) and output.is_file():
            report = (_read_expert_report(output) if native_mode in EXPERT_RESTORE_MODES
                      else json.loads(output.read_text()))
        if native_mode in EXPERT_RESTORE_MODES:
            report.update(passed=False, engineering_complete=False, error_code='expert_native_failure')
        else:
            report.update(passed=False, exception_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    finally:
        write(output, report)
        if 'omnigibson' in sys.modules:
            # Never og.clear() and recreate a simulator with default viewer
            # dimensions between attempts. The parent owns one process/mode.
            sys.modules['omnigibson'].shutdown(due_to_signal=True)
    return 1  # this compatibility probe never issues an execution capability


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--native-mode', choices=('legacy_initial_state', 'native_scene_action_rebuild', 'native_stage_certification', *FRAME0_MODES, *OFFICIAL_MODES, *OFFICIAL_CERT_MODES, FAILURE_TRACE, *GEOMETRY_MODES,SPATIAL_CAPTURE,DOOR_TAIL,'p1_recovery',PAIRED_DOOR_SPEED,IN_SITU_HOLD,*EXPERT_RESTORE_MODES))
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    from benchmarks.b1k2026.data.manifest import digest
    for name, sha in spec['source_sha256'].items():
        if digest(ROOT/name) != sha:
            raise ValueError('restore preflight source changed: '+name)
    row = spec['requests']['requests'][0]
    if digest(row['raw_path']) != row['raw_sha256']:
        raise ValueError('raw HDF5 changed after preview')
    if any(mode in (*OFFICIAL_MODES,*OFFICIAL_CERT_MODES,FAILURE_TRACE,*FRAME0_MODES) for mode in spec['modes']):
        if spec.get('local_exact_boundaries'):
            from benchmarks.b1k2026.simulation.heldout_exact import local_source
            if local_source(ROOT,row)!=spec['official_source']:
                raise ValueError('audited local exact source changed')
        else:
            from benchmarks.b1k2026.simulation.official_raw import verify_source
            verify_source(spec,ROOT)
    if args.worker:
        if args.native_mode not in spec['modes']:
            raise ValueError('native worker mode differs from frozen preflight')
        return worker(spec, args.output, args.native_mode)
    if DOOR_TAIL in spec['modes']:
        from benchmarks.b1k2026.simulation.single_arm_pilot import gpu_available
        gpu, uuid = gpu_available(spec['gpu'], allow_shared=False)
        if uuid != spec.get('simulation_gpu_uuid') or gpu['free_mb'] < 16000:
            raise ValueError('registered idle simulator GPU unavailable; nothing started')
    from benchmarks.b1k2026.simulation.environment import (
        compatibility_paths, evaluator_environment, prepare_isolated_isaac_apps, stop_native_child)
    base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(spec['gpu']))
    behavior = Path(spec['behavior_root'])
    site = Path(spec['python']).parent.parent / 'lib/python3.11/site-packages'
    env = evaluator_environment(base, behavior, site, compatibility_paths(ROOT), suffix=ROOT)
    prepare_isolated_isaac_apps(behavior, env)
    aggregate = dict(protocol=spec['protocol'], registry_sha256=spec['registry_sha256'],
                     source_sha256=spec['source_sha256'], behavior_revision=spec['behavior_revision'],
                     episode=spec['requests']['requests'][0]['source_episode_id'], passed=False, execution_verified=False, attempts=[])
    write(args.output, aggregate)
    native = None
    stopping = False
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        if native is not None and native.poll() is None:
            stop_native_child(native, 20)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for mode in spec['modes']:
        if stopping:
            break
        target = args.output.with_name(args.output.stem+'.'+mode+'.json')
        command = [spec['python'], '-u', '-m', 'benchmarks.b1k2026.simulation.restore_probe',
                   '--spec', str(args.spec), '--output', str(target), '--worker', '--native-mode', mode]
        quiet = (dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) if mode in EXPERT_RESTORE_MODES else {})
        native = subprocess.Popen(command, env=env, cwd=ROOT, **quiet)
        try:
            # Native paired diagnostics restore the scene several times.
            # The single-replay watchdog would stop valid loads too early.
            timeout = (7200 if mode == IN_SITU_HOLD else
                       3600 if mode in ('p1_recovery', PAIRED_DOOR_SPEED, DOOR_TAIL) else
                       1800 if mode in (*EXPERT_RESTORE_MODES,FRAME0_PREFIX) else
                       7200 if mode in ('native_stage_certification',*OFFICIAL_CERT_MODES,FAILURE_TRACE)
                       else 900 + spec['max_actions']//2)
            code = (_wait_expert(native, target, timeout) if mode in EXPERT_RESTORE_MODES
                    else native.wait(timeout=timeout))
        except subprocess.TimeoutExpired:
            code = stop_native_child(native, 20)
            aggregate.setdefault('timeouts', []).append(mode)
        child = (_read_expert_report(target) if mode in EXPERT_RESTORE_MODES
                 else json.loads(target.read_text()) if target.is_file() else {})
        passed = code == 0 and child.get('passed') is True
        error = child.get('error')
        if mode=='official_state_capture' and spec.get('frame0_prefix_reference') is True:
            from .restore_workbench import _frame0_contract_sha256
            reference=child.get("frame0_prefix_reference")
            try:
                samples=validate_prefix_reference(reference,spec["max_actions"])
                if (not passed or stopping or mode in aggregate.get("timeouts",())
                        or child.get("mode")!="official_state_capture"
                        or child.get("official_task_score") is not False
                        or child.get("research_denominator_eligible") is not False
                        or child.get("source_sha256")!=spec["source_sha256"]
                        or child.get("matched_group")!=row["raw_group"]
                        or child.get("official_source")!=spec["official_source"]):
                    raise ValueError("native completed reference identity unavailable")
                aggregate.update(prefix_reference_sha256=_frame0_contract_sha256(reference),
                    prefix_reference_rows=len(samples),prefix_capture_child_sha256=digest(target),
                    full_source_action_sha256=reference["full_source_action_sha256"],
                    official_task_score=False,research_denominator_eligible=False)
            except (ValueError,KeyError,TypeError) as exc:
                passed=False;error=str(exc)
        if mode == 'p1_recovery' and 'isaac_performance_profile' in spec:
            from benchmarks.b1k2026.evaluation.fast_evaluator import load_performance_readback

            receipt = load_performance_readback(target.parent, spec['isaac_performance_profile'],
                                                spec['source_sha256'][FAST_EVALUATOR_SOURCE])
            aggregate['isaac_performance_readback'] = receipt
            if not receipt or not all(receipt.get(phase, {}).get('passed') for phase in ('startup', 'completion')):
                passed = False
                error = error or 'P1 Isaac performance readback missing or failed'
            passed = passed and not stopping
        if mode == DOOR_TAIL:
            from benchmarks.b1k2026.simulation.door_tail_capture import verified_summary
            verified = (verified_summary(child,spec,target.parent)
                        if passed and not stopping and mode not in aggregate.get('timeouts', ()) else None)
            passed = verified is not None
            aggregate['door_tail_capture'] = (verified if passed else
                {'collection_complete':False,'official_task_score':False})
            if not passed and not error:error = 'unverified native door-tail capture'
        if mode in EXPERT_RESTORE_MODES:
            # Collection completion, physical coordinates and byte equality
            # are independent. Never report arbitrary child keys or log text.
            summary = _summarize_expert(child)
            timeout_hit = mode in aggregate.get('timeouts', ())
            engineering = (not timeout_hit and (passed or mode == EXPERT_SE3_CANDIDATE)
                           and _expert_complete(child, summary, spec))
            error = (None if engineering else 'expert_timeout' if timeout_hit else
                     'expert_native_failure' if code else 'expert_terminal_evidence_invalid')
            summary.update(engineering_complete=engineering, error_code=error)
            if not engineering:
                summary.update(coordinate_both_hands_gate=None,coordinate_comparison={})
            if mode == EXPERT_SE3_CANDIDATE:
                raw_phase = child.get('phase')
                runtime_unavailable = raw_phase == 'candidate_runtime_unavailable' and child.get('control_steps') == 0
                if runtime_unavailable or raw_phase == 'candidate_screening':
                    summary['phase'] = raw_phase
                ref = summary['reference']
                positive = (engineering and summary.get('coordinate_both_hands_gate') is True
                            and ref.get('same_registered_sources') is True
                            and ref.get('byte_equal_to_old_430_tcp') is True
                            and ref.get('original_contact_and_hold_gate') is True
                            and ref.get('terminal_15_tick_hold') is True
                            and ref.get('first_right_finger_door_link_closed_command_tick') == 197
                            and ref.get('first_goal_angle_tick') == 394)
                candidate = _summarize_candidate(child.get('candidate_screen'), positive, runtime_unavailable)
                summary.update(positive_control_gate=positive if engineering else None, candidate_screen=candidate)
                decided = (candidate['solver_decision'] in
                           ('screen_rejected','kinematic_candidate_only') if positive else
                           candidate['solver_decision'] == 'not_run_positive_gate')
                if engineering:
                    error = ('expert_candidate_not_decided' if not decided else
                             'expert_candidate_terminal_mismatch' if not passed else None)
                passed = passed and engineering and decided
                summary.update(combination_complete=passed, combination_error_code=error)
                aggregate['expert_se3_candidate_diagnostic'] = summary
            else:
                passed = engineering
                aggregate['expert_door_se3_diagnostic'] = summary
            if passed:
                aggregate.update(passed=True, diagnostic_mode=mode, execution_verified=False,
                                 physical_equivalence_verified=False)
        if mode in ('native_stage_certification', CERTIFY) and not passed:
            error = error or child.get('error') or 'native stage certification failed'
        if mode in (*OFFICIAL_MODES,*OFFICIAL_CERT_MODES,FAILURE_TRACE,*GEOMETRY_MODES,SPATIAL_CAPTURE,DOOR_TAIL,'p1_recovery',PAIRED_DOOR_SPEED,IN_SITU_HOLD,*EXPERT_RESTORE_MODES,'native_stage_certification',*FRAME0_MODES):
            attempt = dict(mode=mode,
                outcome=('capture_complete' if mode==DOOR_TAIL else
                         'diagnostic_complete' if mode==IN_SITU_HOLD else 'probe_passed') if passed else 'failed',
                child_report=target.name,error=error,
                execution_verified=bool(mode==IN_SITU_HOLD and child.get('execution_verified') is True))
            for key in ('replayed_actions','native_full_task_success','replay_complete',
                        'raw_demo_exhausted','native_terminated','native_truncated',
                        'termination_action_index','terminated_at','physical_trace',
                        'frame0_equivalence_verified','physical_equivalence_verified',
                        'controller_config_sha256',
                        'controller_config_source_sha256',
                        'frame0_pose_errors','frame0_truth',
                        'frame0_restore_probe','official_capture_job','official_capture_report_sha256',
                        'frame0_snapshot_sha256','scene_protocol','identity'):
                if key in child:
                    attempt[key] = child[key]
            aggregate['attempts'].append(attempt)
        else:
            aggregate['attempts'].extend(child.get('attempts') or [dict(mode=mode,
                outcome='failed', error=child.get('error', 'native worker produced no attempt record'))])
        aggregate.setdefault('native_returncodes', {})[mode] = code
        if mode in (*OFFICIAL_MODES,CALIBRATE,FAILURE_TRACE,*GEOMETRY_MODES,SPATIAL_CAPTURE,DOOR_TAIL,'p1_recovery',PAIRED_DOOR_SPEED) and passed:
            aggregate.update(passed=True,official_probe_mode=mode,execution_verified=False,
                physical_equivalence_verified=False)
        if mode == 'p1_recovery':
            aggregate['physical_diagnostic'] = {
                key:child[key] for key in ('error','results','pair','control_steps','phase','trace_sha256',
                                         'snapshot_sha256','reference','actual_physics','reason') if key in child
            }
        if mode == PAIRED_DOOR_SPEED:
            aggregate['paired_door_diagnostic'] = {
                key: child[key] for key in ('error','phase','control_steps','pair','reference',
                    'results','comparison','validity','screening','snapshot_sha256','actual_physics',
                    'reason','speed_semantics','contact_scope','trace_sha256','criteria') if key in child
            }
        if mode == IN_SITU_HOLD:
            aggregate['in_situ_hold_diagnostic'] = {
                key: child[key] for key in ('phase', 'control_steps', 'total_step_budget',
                    'requested_steps_per_condition', 'actual_trace_steps', 'results',
                    'start_checks', 'door_contact_source_prefix_steps', 'trace_file', 'trace_sha256',
                    'measurement_validity', 'joint_order', 'joint_specs', 'start_count_per_condition',
                    'additional_independent_starts', 'expansion_reason', 'certified_sources',
                    'door_contact_scope', 'model_invoked', 'policy_invoked',
                    'integrator_invoked', 'actual_physics', 'reason')
                if key in child
            }
            if passed:
                aggregate.update(passed=True, diagnostic_mode=mode, execution_verified=True,
                                 official_task_score=False, research_denominator_eligible=False)
        if mode in ('native_stage_certification',CERTIFY) and code==0 and child.get('passed') is True:
            aggregate.update(passed=True,scene_protocol=child['scene_protocol'],
                bundle_sha256=child['bundle_sha256'],certified_stage_ids=child['certified_stage_ids'])
        if mode == FRAME0_PREFIX:
            complete=(passed and not stopping and mode not in aggregate.get("timeouts",())
                      and child.get("mode")==FRAME0_PREFIX
                      and child.get("official_task_score") is False
                      and child.get("research_denominator_eligible") is False
                      and child.get("prefix_complete") is True
                      and child.get("replayed_actions")==spec["max_actions"]
                      and child.get("frame0_equivalence_verified") is True
                      and child.get("source_sha256")==spec["source_sha256"]
                      and child.get("prefix_reference_sha256")==spec["frame0_capture"]["prefix_reference_sha256"]
                      and verified_prefix_rows(child,spec))
            if not complete:
                aggregate["attempts"][-1].update(outcome="failed",error=error or "prefix collection incomplete or unverified")
            aggregate.update(passed=complete,diagnostic_mode=mode,execution_verified=False,
                physical_equivalence_verified=False,official_task_score=False,research_denominator_eligible=False,
                prefix_complete=complete,prefix_summary=child.get("prefix_summary") if complete else None,
                prefix_physics_readback=child.get("prefix_physics_readback") if complete else None,
                prefix_reference_sha256=child.get("prefix_reference_sha256") if complete else None,
                full_source_action_sha256=child.get("full_source_action_sha256") if complete else None,
                prefix_child_sha256=digest(target) if complete else None)
        if mode == FRAME0_FULL:
            for key in ('replayed_actions','native_full_task_success','replay_complete',
                        'raw_demo_exhausted','native_terminated','native_truncated',
                        'termination_action_index','terminated_at','physical_trace',
                        'frame0_equivalence_verified','physical_equivalence_verified',
                        'controller_config_sha256',
                        'controller_config_source_sha256',
                        'frame0_pose_errors','frame0_truth',
                        'frame0_restore_probe','official_capture_job',
                        'official_capture_report_sha256','frame0_snapshot_sha256','scene_protocol','identity'):
                if key in child:
                    aggregate[key] = child[key]
            if passed:
                aggregate.update(passed=True,execution_verified=True,
                    official_task_score=False,research_denominator_eligible=False)
        write(args.output, aggregate)
    if spec['modes']==list(GEOMETRY_MODES):
        # Both distinct native measurements must complete. No partial
        # serving-only result is presented as complete geometry calibration.
        aggregate['passed']=False
        if not stopping and all(aggregate.get('native_returncodes',{}).get(m)==0 for m in GEOMETRY_MODES):
            try:
                children=[json.loads(args.output.with_name(args.output.stem+'.'+m+'.json').read_text())
                          for m in GEOMETRY_MODES]
                if not all(c.get('passed') is True and c.get('control_actions')==0 for c in children):
                    raise ValueError('geometry capture child evidence incomplete')
                from benchmarks.b1k2026.simulation.geometry_capture import combine_calibration
                aggregate['combined_calibration']=combine_calibration(args.output.parent)
                aggregate['passed']=True
            except Exception as exc:
                aggregate['error']=str(exc)
        write(args.output,aggregate)
    return 130 if stopping else 0 if aggregate['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
