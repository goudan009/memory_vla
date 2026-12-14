"""Thin adapter to the pinned OFFICIAL DataPlaybackWrapper.

No custom deserializer, no vector offsets, no patched upstream. Candidate
scenes are not certified until tested in a fresh normal dynamics environment.
"""
import importlib.util
import json
from pathlib import Path

VISUAL="official_visual_replay"
CAPTURE="official_state_capture"
SMOKE="official_snapshot_smoke"
MODES=(VISUAL,CAPTURE,SMOKE)


class EndProbe(Exception):
    pass


def callback_boundary(call_index, step):
    """Pinned wrapper invokes initial load+propagation, then before/after step.

    Verify against the wrapper's actual current_episode_step_count. Frame N
    after the final action is not assumed to be explicitly loaded.
    """
    if type(call_index) is not int or call_index<0 or type(step) is not int or step<0:
        raise ValueError("invalid callback cursor")
    if call_index<2:
        if step!=0:
            raise ValueError("official initial callback sequence changed")
        return 0,"initial_load" if call_index==0 else "initial_propagated"
    frame,phase=divmod(call_index-2,2)
    if frame!=step:
        raise ValueError("official callback/frame convention changed")
    return frame,"before_action" if phase==0 else "after_action"


def scene_bindings(scene,task):
    return {key:None if entity is None else dict(name=entity.name,
        system=entity.name in scene.available_systems)
        for key,entity in task.object_scopes[0].items()}


def restore_bindings(scene,task,bindings):
    if set(task.object_scopes[0])!=set(bindings):
        raise ValueError("native task scope changed")
    for key,value in bindings.items():
        obj=None if value is None else (
            scene.get_system(value["name"],force_init=False) if value["system"]
            else scene.object_registry("name",value["name"]))
        if value is not None and obj is None:
            raise ValueError("native task binding missing: "+key)
        task.object_scopes[0][key]=obj


def pose_inventory(scene,robot):
    def pose(obj):
        p,q=obj.get_position_orientation()
        return dict(position=p.detach().cpu().tolist(),quaternion=q.detach().cpu().tolist())
    return dict(objects={obj.name:pose(obj) for obj in scene.objects},
        robot_joints=robot.get_joint_positions().detach().cpu().tolist())


def pose_errors(before,after):
    if set(before["objects"])!=set(after["objects"]):
        raise ValueError("native scene object topology changed")
    def error(a,b):
        if len(a)!=len(b) or not a:
            raise ValueError("native pose dimension changed")
        import math
        if not all(math.isfinite(v) for v in [*a,*b]):
            raise ValueError("nonfinite pose")
        return max(abs(x-y) for x,y in zip(a,b))
    positions=[]
    quaternions=[]
    for key,v in before["objects"].items():
        a=after["objects"][key]
        positions.append(error(v["position"],a["position"]))
        quaternions.append(min(error(v["quaternion"],a["quaternion"]),
            error(v["quaternion"],[-x for x in a["quaternion"]])))
    return dict(max_object_position_error=max(positions,default=0.),
        max_object_quaternion_error=max(quaternions,default=0.),
        max_robot_joint_error=error(before["robot_joints"],after["robot_joints"]))


def capture_rgb(env,root,frame):
    """Boundary RGB evidence, never used by the policy or physical success gate."""
    import numpy as np
    from PIL import Image
    import omnigibson as og
    og.sim.render()
    observations,_=env.env.get_obs()
    obs=observations[0]
    files={}
    for key,value in obs.items():
        if not key.endswith("::rgb"):
            continue
        data=np.asarray(value.detach().cpu())
        if data.ndim!=3 or data.shape[-1] not in (3,4) or data.dtype!=np.uint8:
            raise ValueError("unexpected official RGB shape/dtype: "+key)
        name="frame%06d-"%frame+key.replace("::","-").replace(":","-")+".png"
        if Path(name).name!=name:
            raise ValueError("invalid observation key")
        path=root/name
        if path.exists():
            raise ValueError("boundary RGB already exists")
        Image.fromarray(data[:,:,:3]).save(path)
        files[key]=name
    if not files:
        raise ValueError("official RGB observation keys missing")
    return files


def official_scene_spec(behavior_root, task_id):
    """Delegate scene and room selection to the pinned official replay script."""
    from benchmarks.b1k2026.data.manifest import digest
    script=Path(behavior_root)/"OmniGibson/scripts/learning/replay_obs.py"
    module_spec=importlib.util.spec_from_file_location("b1k_official_replay_obs",script)
    official=importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(official)
    task=official._get_task_name_from_task_id(task_id)
    scene=official._load_challenge_available_tasks()[task][0]["scene_model"]
    full=official._find_full_scene_file(task,scene)
    rooms=official._load_room_instances(task)
    return dict(full_scene_file=full,load_room_instances=rooms,
                upstream_script_sha256=digest(script),full_scene_sha256=digest(full))


def create_official_playback(scene_spec, *, raw_path, output_path, rgb, dynamic, render_iterations):
    """Common native HDF5 playback initialization for diagnostic callers.

    Preserve the established observation and physics profiles: RGB evidence
    uses the 224px diagnostic camera configuration, contact-only readback
    does not configure cameras or render. No episode selection or action
    execution is performed here.
    """
    from omnigibson.envs import HDF5PlaybackWrapper
    from omnigibson.eval.utils.eval_utils import PROPRIOCEPTION_INDICES
    options = dict(input_path=raw_path, output_path=str(output_path),
        full_scene_file=scene_spec["full_scene_file"],
        load_room_instances=scene_spec["load_room_instances"],
        robot_obs_modalities=["proprio", "rgb"] if rgb else ["proprio"],
        robot_proprio_keys=list(PROPRIOCEPTION_INDICES["R1Pro"].keys()),
        include_contacts=dynamic, include_robot_control=dynamic,
        n_render_iterations=render_iterations, include_task=True,
        overwrite=False, flush_every_n_traj=1, flush_every_n_steps=0)
    if rgb:
        options["robot_sensor_config"] = {
            "VisionSensor": {"sensor_kwargs": {"image_height": 224, "image_width": 224}},
            "zed_link:Camera:0": {"sensor_kwargs": {
                "horizontal_aperture": 40.0, "image_height": 224, "image_width": 224}},
        }
    env = HDF5PlaybackWrapper.create_from_hdf5(**options)
    env.load_observation_space()
    return env


def restore_legacy_carry_grasp(env, frame, source_truth):
    """Reconstruct missing legacy AG metadata at a carry/place capture boundary.

    Old serialized demonstrations may omit AG joint state entirely. Only use
    native assisted-grasp contact/raycast checks and a closing controller;
    never teleport the bag or assert a successful grasp. This is a derived
    initial condition, not a claim that the raw serialization contained AG.
    Failed reconstruction restores the original state and remains invalid.
    """
    import omnigibson as og
    from omnigibson.controllers import ControllerView, ControlType, IsGraspingState
    from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS
    from .semantic_trace import physical_observation

    robot = env.robots[0][0]
    evidence = dict(origin="legacy_native_contact_reconstruction", frame=frame,
                    source_truth=dict(source_truth), accepted=False)
    if (robot.grasping_mode != "assisted" or source_truth["held"]
            or source_truth["grasp_unknown"] or not source_truth["open"]
            or source_truth["inside"] or source_truth["on_bar"]):
        evidence["reason"] = "source is not an unbound carry-state candidate"
        return source_truth, evidence
    bag = env.scene.object_registry("name", OBJECTS["bag"])
    if bag is None:
        raise ValueError("audited carry bag missing")
    original = og.sim.dump_state(serialized=False)
    before = pose_inventory(env.scene, robot)
    accepted = False
    try:
        # Refresh the contact tensor mirrors after loading the recorded pose.
        for _ in range(4):
            og.sim.step_physics()
        for obj in env.scene.objects:
            obj.clear_states_cache()
        candidates = []
        for arm in robot.arm_names:
            if robot.is_grasping(arm) != IsGraspingState.FALSE:
                continue
            group, index = robot.controllers[f"gripper_{arm}"]
            control = ControllerView.get_control(group, index)
            if control is None:
                continue
            dofs = ControllerView.get_dof_idx(group)
            position = ControllerView.get_control_type(group) == ControlType.POSITION
            if robot._grasping_direction == "lower":
                closing = bool((control < robot.joint_upper_limits[dofs]).any()) if position else bool((control < 0).any())
            else:
                closing = bool((control > robot.joint_lower_limits[dofs]).any()) if position else bool((control > 0).any())
            if not closing:
                continue
            candidate = robot._calculate_in_hand_object(arm=arm)
            # The pinned native API requires two contacting fingers and
            # raycast agreement in assisted mode.
            if candidate is not None and candidate[0] is bag:
                candidates.append((arm, candidate[1]))
        if len(candidates) != 1:
            evidence["reason"] = "no unique native closing two-finger bag contact"
            evidence["candidate_arms"] = [arm for arm, _ in candidates]
            return source_truth, evidence
        arm, link = candidates[0]
        robot._maybe_establish_grasp(target_obj=bag, target_link_name=link, arm=arm)
        for _ in range(4):
            og.sim.step_physics()
        for obj in env.scene.objects:
            obj.clear_states_cache()
        truth = physical_observation(env, frame)["truth"]
        errors = pose_errors(before, pose_inventory(env.scene, robot))
        evidence.update(arm=arm, link=link, resulting_truth=truth, pose_errors=errors)
        # Use the existing direct-capture stability tolerance. Do not accept
        # a displaced source pose or a grasp that immediately releases.
        accepted = (robot.is_grasping(arm, candidate_obj=bag) == IsGraspingState.TRUE
                    and truth["held"] and not truth["grasp_unknown"]
                    and truth["open"] and not truth["inside"] and not truth["on_bar"]
                    and all(0 <= value <= 0.003 for value in errors.values()))
        evidence["accepted"] = accepted
        if not accepted:
            evidence["reason"] = "native grasp or source-pose stability check failed"
        return (truth if accepted else source_truth), evidence
    finally:
        if not accepted:
            og.sim.load_state(original, serialized=False)
            for obj in env.scene.objects:
                obj.clear_states_cache()


def run_replay(spec,output,write,mode):
    import omnigibson as og
    from omnigibson.macros import gm
    from benchmarks.b1k2026.data.manifest import digest
    from .official_raw import matching_group
    from .semantic_trace import physical_observation
    row=spec["requests"]["requests"][0]
    raw=spec["official_source"]["path"]
    group=matching_group(raw,row["raw_path"],row["raw_group"])
    scene_spec=official_scene_spec(spec["behavior_root"],40)
    rooms=scene_spec["load_room_instances"]
    dynamic=mode==CAPTURE
    gm.ENABLE_TRANSITION_RULES=False
    gm.VISUAL_ONLY=not dynamic
    target=output.parent/("official-playback-"+mode+".hdf5")
    if target.exists():
        raise ValueError("fresh probe output required")
    report=dict(mode=mode,passed=False,execution_verified=False,
        physical_equivalence_verified=False,official_source=spec["official_source"],
        matched_group=group,source_episode_id=8180,registry_sha256=spec["registry_sha256"],
        upstream_script_sha256=scene_spec["upstream_script_sha256"],full_scene_sha256=scene_spec["full_scene_sha256"],
        room_instances=rooms,include_contacts=dynamic,include_robot_control=dynamic,
        source_sha256=spec["source_sha256"],frames={},snapshots={})
    write(output,report)
    env=create_official_playback(scene_spec,raw_path=raw,output_path=target,
        rgb=True,dynamic=dynamic,render_iterations=1)
    limit=spec["max_actions"]
    starts={q["start_action_index"]:q for q in spec["requests"]["requests"]}
    boundaries={0,limit}|{q[k] for q in spec["requests"]["requests"]
        for k in ("start_action_index","end_action_index_exclusive") if q[k]<=limit}
    count=0
    def callback():
        nonlocal count
        frame,phase=callback_boundary(count,env.current_episode_step_count)
        count+=1
        if phase=="before_action" and frame in boundaries:
            trace=physical_observation(env,frame)
            report["frames"][str(frame)]=trace
            # These are visual comparisons, not a privileged policy input.
            try:
                trace["rgb_files"]=capture_rgb(env,output.parent,frame)
            except Exception as exc:
                trace["rgb_error"]=str(exc)
            # Only active-contact playback may produce candidates. This is
            # still a 1000Hz playback environment, NOT native rollout physics.
            if dynamic and frame in starts:
                q=starts[frame]
                robot=env.robots[0][0]
                truth=trace["truth"]
                reconstruction=None
                from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS
                if q["stage_id"] in (STAGE_IDS[4], STAGE_IDS[5]) and not truth["held"]:
                    truth,reconstruction=restore_legacy_carry_grasp(env,frame,truth)
                    trace["grasp_reconstruction"]=reconstruction
                path=output.parent/("candidate-"+q["occurrence_id"]+".scene.json")
                if path.exists():
                    raise ValueError("snapshot evidence already exists")
                og.sim.save(json_paths=[str(path)])
                if not path.is_file():
                    raise ValueError("official native scene save did not produce a file")
                report["snapshots"][q["occurrence_id"]]=dict(request=q,
                    path=path.name,sha256=digest(path),bindings=scene_bindings(env.scene,env.task),
                    pose_inventory=pose_inventory(env.scene,robot),truth=truth,
                    grasp_reconstruction=reconstruction,restore_verified=False)
            write(output,report)
        if phase=="before_action" and frame>=limit:
            raise EndProbe()
    try:
        env.playback_episode(episode_id=int(group.split("_")[1]),record_data=False,
            post_state_update_callback=callback)
    except EndProbe:
        pass
    required={n for n in boundaries if n<row["source_action_length"]}
    report["passed"]=required<=set(map(int,report["frames"]))
    report["callback_count"]=count
    report["last_frame_loaded"]=max(map(int,report["frames"]),default=-1)
    report["reason"]="official playback readback only; no native physical certification"
    write(output,report)
    return 0 if report["passed"] else 1


def run_smoke(spec,output,write):
    """Restore one candidate via native save/restore and replay actual door skill.

    Adapted design: Robot-Learning-Collective/behavior-1k-solution-2026,
    agent/practice/practice_snapshots.py @68c7f91, Apache-2.0.
    Calls native OG APIs; does not import that project's agent or pickle files.
    """
    import omnigibson as og
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
    from .official_raw import matching_group
    from .stage_scene import load_raw_scene
    from .semantic_trace import physical_observation
    packet=spec["capture"]
    path=Path(packet["path"])
    if path.is_symlink() or digest(path)!=packet["snapshot"]["sha256"]:
        raise ValueError("candidate scene changed")
    row=dict(packet["snapshot"]["request"])
    candidate=spec["official_source"]
    row["raw_group"]=matching_group(candidate["path"],row["raw_path"],row["raw_group"])
    row.update(raw_path=candidate["path"],raw_sha256=candidate["sha256"])
    env,robot,identity,actions,_=load_raw_scene(row,spec["behavior_root"],
        spec["registry_sha256"],spec["behavior_revision"])
    # Snapshot import may reconcile scene topology; rebind task instances by
    # name exactly as the referenced 2026 practice implementation does.
    og.sim.restore([str(path)])
    restore_bindings(env.scene,env.task,packet["snapshot"]["bindings"])
    robot=env.robots[0][0]
    errors=pose_errors(packet["snapshot"]["pose_inventory"],pose_inventory(env.scene,robot))
    start,end=row["start_action_index"],row["end_action_index_exclusive"]
    ref="door"
    predicates=Task40Predicates(env.scene,robot,{ref:dict(stage_id=row["stage_id"])})
    initial=physical_observation(env,start)
    # Record errors and do not declare them calibrated or certify them.
    report=dict(mode=SMOKE,passed=False,execution_verified=False,restore_verified=False,
        identity=identity,pose_errors=errors,initial=initial,source=packet,
        precondition=predicates.precondition(dict(stage_id=row["stage_id"],goal_ref=ref)),
        initial_goal_false=not predicates.goal(ref),steps=0)
    write(output,report)
    if not report["precondition"] or not report["initial_goal_false"]:
        return 1
    # Diagnostic roundtrip limit follows published practice code; not a
    # general physical acceptance tolerance or user-approved calibration.
    report["practice_reference_pose_threshold"]=1e-4
    if any(v>1e-4 for v in errors.values()):
        report["reason"]="native pose readback differs from candidate"
        write(output,report)
        return 1
    for index in range(start,end):
        _,_,terminated,truncated,_=env.step(actions[index])
        report["steps"]+=1
        if predicates.goal(ref):
            report["passed"]=True
            break
        if bool(terminated[0] or truncated[0]):
            break
    report["final"]=physical_observation(env,start+report["steps"])
    report["reason"]="door remainder smoke only; not a certified snapshot or model rollout"
    write(output,report)
    return 0 if report["passed"] else 1
