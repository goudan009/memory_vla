"""Native single-scene diagnostic worker; official full-task evaluator unchanged."""
import argparse
import json
from pathlib import Path
import signal
import time

ROOT=Path(__file__).resolve().parents[3]

# Match upstream BatchedEvaluator._apply_robot_eval_settings() so stage
# diagnostics share the exact camera FOV and base inertia of full-task eval.
EVAL_BASE_LINK_MASS = 250.0
EVAL_HEAD_HORIZONTAL_APERTURE = 40.0
_R1_MODELS = ("r1", "r1pro")
ACTION_MUX_SOURCES = (
    'benchmarks/b1k2026/evaluation/action_mux_client.py',
    'benchmarks/b1k2026/inference/server.py',
    'benchmarks/b1k2026/inference/action_mux.py',
    'benchmarks/b1k2026/inference/action_mux_rules.py',
    'benchmarks/b1k2026/inference/action_mux_control.py',
    'benchmarks/b1k2026/inference/action_safety.py',
)


def emit_native_stage_warm_marker(event, tick):
    """Only a successfully returned native application/receipt emits this."""
    if event=='step' and type(tick) is int and tick==1:
        print("STAGE_MILESTONE "+json.dumps(dict(event='first_native_step_completed',tick=1)),flush=True)


def install_stage_action_mux_receipts(evaluator, robot, output, current_unit, current_tick):
    """Confirm the single stage environment only after native application returns."""
    from .evaluator import action_mux_pending, confirm_action_mux_application
    original_apply = evaluator._apply_actions

    def apply(actions, active_env_indices):
        if list(active_env_indices) != [0] or current_unit() is None:
            raise RuntimeError('Action Mux stage application requires one active registered unit')
        wire = action_mux_pending(evaluator, actions[0])
        if wire is None:
            raise RuntimeError('Action Mux stage action has no pending server receipt')
        result = original_apply(actions, active_env_indices)
        unit = current_unit()
        confirm_action_mux_application(evaluator, wire, actions[0], robot, output,
            unit.get('attempt_artifact_id', unit['unit_id']), current_tick() + 1)
        return result

    evaluator._apply_actions = apply


def _head_sensor_name(robot_camera_names):
    head_camera_name = (robot_camera_names or {}).get("head")
    if not head_camera_name:
        raise ValueError("head camera role missing from robot_camera_names")
    return head_camera_name.split("::", 1)[1] if "::" in head_camera_name else head_camera_name


def read_robot_eval_settings(robot, head_sensor_name):
    """Read back live head camera aperture and base mass for auditability."""
    sensors = getattr(robot, "sensors", None) or {}
    if head_sensor_name not in sensors:
        raise ValueError(f"head camera sensor missing from robot.sensors: {head_sensor_name}")
    sensor = sensors[head_sensor_name]
    base_link = getattr(robot, "base_footprint_link", None)
    if base_link is None:
        raise ValueError("robot missing base_footprint_link")
    return dict(
        head_camera_sensor=head_sensor_name,
        head_horizontal_aperture=float(sensor.horizontal_aperture),
        base_footprint_link_mass=float(base_link.mass),
    )


def apply_robot_eval_settings(
    evaluator,
    sim,
    *,
    base_link_mass=EVAL_BASE_LINK_MASS,
    head_horizontal_aperture=EVAL_HEAD_HORIZONTAL_APERTURE,
):
    """Apply and verify BatchedEvaluator robot physics and head-camera FOV settings."""
    robots = [state.env_accessor.robot for state in evaluator.instance_eval_states]
    if not robots:
        raise ValueError("no evaluator robots available for robot eval settings")
    expected_mass = float(base_link_mass)
    expected_aperture = float(head_horizontal_aperture)
    is_r1 = [str(getattr(r, "model", "")).lower() in _R1_MODELS for r in robots]
    if any(is_r1):
        sim.stop()
        try:
            for r, matched in zip(robots, is_r1):
                if matched:
                    r.base_footprint_link.mass = expected_mass
        finally:
            sim.play()
    head_sensor = _head_sensor_name(getattr(evaluator, "robot_camera_names", None))
    for r in robots:
        if head_sensor not in r.sensors:
            raise ValueError(f"head camera sensor missing from robot.sensors: {head_sensor}")
        r.sensors[head_sensor].horizontal_aperture = expected_aperture
    actual = read_robot_eval_settings(robots[0], head_sensor)
    if abs(actual["head_horizontal_aperture"] - expected_aperture) > 1e-3:
        raise ValueError(
            f"head horizontal_aperture mismatch: got {actual['head_horizontal_aperture']}, expected {expected_aperture}"
        )
    if any(is_r1) and abs(actual["base_footprint_link_mass"] - expected_mass) > 1e-3:
        raise ValueError(
            f"base_footprint_link mass mismatch: got {actual['base_footprint_link_mass']}, expected {expected_mass}"
        )
    receipt = dict(
        **actual,
        expected_head_horizontal_aperture=expected_aperture,
        expected_base_footprint_link_mass=expected_mass,
        source="BatchedEvaluator._apply_robot_eval_settings",
    )
    evaluator.robot_eval_settings = receipt
    return receipt


def make_raw_evaluator_class(
    base_cls,
    *,
    env,
    robot,
    roles,
    sim,
    base_link_mass=EVAL_BASE_LINK_MASS,
    head_horizontal_aperture=EVAL_HEAD_HORIZONTAL_APERTURE,
):
    """Build single-scene evaluator preserving BatchedEvaluator robot/camera settings."""
    class RawEvaluator(base_cls):
        def load_env(self, env_wrapper):
            self.robot_name = robot.name
            self.robot_eval_config = {'camera_sensor_names': roles}
            return env

        def _apply_robot_eval_settings(self):
            return apply_robot_eval_settings(
                self,
                sim,
                base_link_mass=base_link_mass,
                head_horizontal_aperture=head_horizontal_aperture,
            )

        def load_metrics(self, env_accessor):
            # StageRunner supplies diagnostics; never aggregate official Q.
            return []

    return RawEvaluator


def grasp_kinematics(robot, physical):
    """Read-only errors to the bag origin; never supplied to the policy."""
    import math
    bag = physical['object_poses']['bag']['position']
    x, y, z, w = physical['robot_pose']['quaternion']
    rotation = ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
                (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
                (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))
    joints = physical['joint_positions']
    arms = {}
    for arm in robot.arm_names:
        position = robot.get_eef_position(arm).detach().cpu().tolist()
        error = [p-b for p, b in zip(position, bag)]
        indices = robot.gripper_control_idx[arm].detach().cpu().tolist()
        arms[str(arm)] = dict(eef_world_m=position, eef_minus_bag_world_m=error,
            eef_minus_bag_robot_m=[sum(rotation[j][i]*error[j] for j in range(3)) for i in range(3)],
            distance_to_bag_origin_m=math.sqrt(sum(v*v for v in error)),
            gripper_joint_positions=[joints[i] for i in indices])
    return dict(reference='bag object origin, not a demonstrated grasp contact target',
                robot_axes='base frame: +x forward, +y left, +z up', arms=arms)


def update_grasp_events(events, previous, measurement, tick):
    """Operational event definitions, separate from certified task success."""
    for arm, row in measurement['arms'].items():
        found = events.setdefault(arm, {})
        if row['distance_to_bag_origin_m'] <= 0.10:
            found.setdefault('first_within_10cm', dict(control_tick=tick, **row))
        q = row['gripper_joint_positions']
        old = previous.get(arm)
        # Pinned R1Pro opens at q=0.05; decreasing finger q means closing.
        if old is not None and len(q) == len(old) and q and sum(old)/len(old)-sum(q)/len(q) >= 1e-4:
            found.setdefault('first_observed_closing', dict(control_tick=tick, **row))
        previous[arm] = q


def measure_target_stage(plan):
    return plan['selection']['stage_ids']==['task040_1967bff4ce71'] and len(plan['units'])==1


def base_pose_terminal_policy_metadata(policy, root):
    """A changed/disappeared service invalidates the measured unit, not its physics evidence."""
    from .stage_runner import verify_base_pose_policy
    try:
        verify_base_pose_policy(policy, root)
    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:
        return dict(valid=False, sequence_success=False, stage_base_pose_policy_verified=False,
                    invalid_reason='base pose terminal policy identity: '+str(exc))
    return dict(stage_base_pose_policy_verified=True)


def run(spec,output):
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.stages.registry import StageRegistry
    from .stage_bundle import catalog_root,load_plan_source,EXECUTION_SOURCES
    from .stage_job import execute_stage_plan
    from .isaac_stage_backend import IsaacStageBackend
    from .task40_predicates import Task40Predicates
    from benchmarks.b1k2026.simulation.stage_states import NativeStateStore
    plan=spec['stage_plan']
    owner=Path(spec.get('owner_output',str(output))).resolve(strict=True)
    job=json.loads((owner/'job.json').read_text())
    binding=job
    if owner != output:
        if output.parent != owner or output.is_symlink():
            raise ValueError('invalid diagnostic parent output')
        child=next((c for c in job.get('parallel_environments',[]) if c['output']==str(output)),None)
        if child is None:
            raise ValueError('diagnostic child not bound to parent job')
        binding=dict(stage_plan=child['eval_spec'].get('stage_plan'),policy_identity=child['serve_spec'])
    if (binding.get('stage_plan')!=plan or binding['policy_identity']['host']!=spec['host']
            or binding['policy_identity']['port']!=spec['port']
            or job['checkpoint_sha256']!=plan['checkpoint_sha256']):
        raise ValueError('diagnostic launch identity changed')
    # Retain the lane's single artifact writer, but reconstruct the native scene
    # from this certified source's own raw episode/settings (never reuse another layout).
    artifact_plan=plan
    if 'source_parts' in plan:
        part=spec.get('source_part')
        if type(part) is not int or not 0<=part<len(plan['source_parts']):
            raise ValueError('missing certified source part')
        plan=plan['source_parts'][part]['plan']
    elif 'source_part' in spec:
        raise ValueError('unexpected source override')
    from .stage_bundle import RECOVERY_SOURCES
    feedback = plan.get("recovery_mode")
    if (feedback not in (None, "native-v1", "feedback-v1")
            or feedback != job.get("request", {}).get("recovery_mode")
            or feedback != job.get("recovery_mode")):
        raise ValueError("stage feedback disagrees with frozen job request")
    mux = spec.get('action_mux')
    if mux is not None:
        from benchmarks.b1k2026.inference.workbench import action_mux_settings_from_service
        if (mux != plan.get('action_mux') or mux != job.get('action_mux')
                or mux != action_mux_settings_from_service(binding['policy_identity'])
                or feedback):
            raise ValueError('stage Action Mux settings disagree with frozen job/service')
    from .stage_bundle import BASE_POSE_SOURCES
    from .stage_runner import validate_base_pose_request
    pose = plan.get('stage_base_pose')
    if (pose is not None or 'stage_base_pose' in job.get('request', {})
            or any('stage_base_pose' in u for u in plan['units'])):
        checked = validate_base_pose_request(job['request'],
            execution=plan['selection']['execution'], stage_ids=plan['selection']['stage_ids'])
        if (checked is None or pose != checked or feedback or mux or plan.get('door_condition') is not None
                or plan.get('stage_gripper_intervention') is not None
                or plan.get('checkpoint_sha256') != job['request']['checkpoint_sha256']
                or plan.get('bundle_job') != job['request']['capture_job_id']
                or len(plan['units']) != job['request']['rollouts']
                or any(u.get('stage_base_pose') != pose or u.get('seed') != job['request']['seed']+i
                    or u.get('source_episode_id') != 8180
                    or list((u.get('budgets') or {}).values()) != [858]
                    for i,u in enumerate(plan['units']))):
            raise ValueError('base pose disagrees with frozen native job')
        from .stage_runner import base_pose_binding, verify_base_pose_policy
        frozen=base_pose_binding(job)
        if job.get('stage_base_pose_sha256')!=frozen or spec.get('stage_base_pose_sha256')!=frozen:
            raise ValueError('base pose worker preview binding changed')
        verify_base_pose_policy(binding['policy_identity'], ROOT)
    from .stage_runner import REAL_NAV_ANCHOR,navigation_window_binding,validate_navigation_window_request
    anchor_mode=plan.get('navigation_observation_mode')==REAL_NAV_ANCHOR
    if anchor_mode:
        validate_navigation_window_request(job['request'],execution=plan['selection']['execution'],stage_ids=plan['selection']['stage_ids'])
        if (owner!=output or feedback or mux or job.get('gripper_te_mode') is not None
                or job.get('navigation_observation_sha256')!=navigation_window_binding(job)):
            raise ValueError('real anchor worker preview identity changed')
        from .stage_runner import verify_base_pose_policy,real_anchor_policy_identity
        verify_base_pose_policy(binding['policy_identity'], ROOT,identity=real_anchor_policy_identity)
    from .stage_runner import CHUNK_SOURCES,stage_chunk_binding
    chunk = plan.get('stage_chunk_ack') is True
    if any(x for x in (chunk, 'stage_chunk_ack' in job.get('request',{}),
                       'stage_chunk_ack' in binding['policy_identity'], 'stage_chunk_sha256' in spec)):
        frozen=stage_chunk_binding(job)
        if ((owner!=output and 'source_parts' not in artifact_plan) or not chunk
                or job.get('stage_chunk_sha256')!=frozen or spec.get('stage_chunk_sha256')!=frozen):
            raise ValueError('stage chunk worker binding changed')
        from .stage_runner import stage_chunk_policy_identity, verify_base_pose_policy
        verify_base_pose_policy(binding['policy_identity'], ROOT, identity=stage_chunk_policy_identity)
    sources = (CHUNK_SOURCES if chunk else ()) + EXECUTION_SOURCES + (RECOVERY_SOURCES if feedback else ()) + (ACTION_MUX_SOURCES if mux else ()) + (BASE_POSE_SOURCES if pose is not None or anchor_mode else ())
    if set(plan['source_sha256'])!=set(sources):
        raise ValueError('incomplete native diagnostic source binding')
    for name,sha in plan['source_sha256'].items():
        if digest(ROOT/name)!=sha:
            raise ValueError('diagnostic source changed: '+name)
    bound=plan.get('bound_diagnostic')
    from .native_diagnostic_contract import CAPABILITY, config as native_config
    native_capture=native_config(spec.get('native_diagnostics'))
    if native_capture and (bound or job.get('native_diagnostics')!=native_capture
            or binding['policy_identity'].get('native_diagnostics_capability')!=CAPABILITY):
        raise ValueError('native diagnostic capture does not match frozen job/service')
    if bool(bound)!=(binding['policy_identity'].get('residual_diagnostic')=='bound'):
        raise ValueError('bound stage and serving identity mismatch')
    if bound:
        from .bound_stage_client import SCHEMA, STRIDE, MAX_SAMPLES, SOURCE_FILES
        if (bound.get('schema')!=SCHEMA or bound.get('stride')!=STRIDE
                or bound.get('max_samples')!=MAX_SAMPLES
                or set(bound.get('source_sha256',{}))!=set(SOURCE_FILES)
                or any(digest(ROOT/name)!=sha for name,sha in bound['source_sha256'].items())
                or len(plan['units'])!=1 or not job.get('job_id')):
            raise ValueError('frozen diagnostic capture contract changed')
    registry=StageRegistry.load(catalog_root(ROOT)/'task040.json')
    if registry.sha256!=plan['registry_sha256']:
        raise ValueError('diagnostic registry changed')
    resolved=load_plan_source(ROOT,registry,plan)
    if resolved['bundle']['source_episode_id']!=plan['source_episode_id']:
        raise ValueError('native snapshot belongs to another demonstration')
    direct=plan.get('snapshot_source')=='direct_capture'
    bundle=resolved['bundle']
    from .isaac_stage_backend import DOOR_OPEN_STAGE
    if DOOR_OPEN_STAGE in plan["selection"]["stage_ids"]:
        from .stage_bundle import calibrated_door
        calibration=calibrated_door(ROOT,registry,resolved)
        if plan.get("door_completion")!=calibration:
            raise ValueError("opening completion calibration differs from frozen plan")
        for goal in bundle["goals"].values():
            if goal["stage_id"]==DOOR_OPEN_STAGE:
                goal["door_completion"]=calibration
    from .evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
    preload_cffi()
    preload_numba()
    preload_transport()
    configure_simulation_app(output)
    import omnigibson as og
    from omegaconf import OmegaConf
    from omnigibson.eval import evaluator as og_evaluator
    from omnigibson.eval.evaluator import BatchedEvaluator
    from omnigibson.eval.utils.eval_utils import seed_everything
    from omnigibson.eval.utils.obs_utils import create_video_writer
    from benchmarks.b1k2026.simulation.stage_scene import load_raw_scene
    seed_everything(bundle['settings']['seed'])
    env,robot,identity,_,roles=load_raw_scene(bundle['raw_request'],spec['behavior_root'],
        registry.sha256,bundle['behavior_revision'] if direct else bundle['identity']['behavior_revision'])
    if not direct and identity!=bundle['identity']:
        raise ValueError('reconstructed scene, assets or controller changed')
    from benchmarks.b1k2026.simulation.official_stage_store import OfficialSceneStore,PROTOCOL as OFFICIAL_SCENE_PROTOCOL
    if direct:
        from .stage_runner import InvalidStageState
        class DirectSceneStore(OfficialSceneStore):
            def snapshot_path(self,entry):
                path=self.root/entry['capture_filename']
                if (path.parent!=self.root or path.is_symlink() or entry['identity']!=self.identity
                        or digest(path)!=entry['state_sha256']):
                    raise InvalidStageState('native capture snapshot identity changed')
                return path
            def restore(self,entry):
                settings=bundle['settings']
                result=self.probe_restore(entry,**{k:settings[k] for k in
                    ('propagation_steps','roundtrip_atol','stability_atol')})
                if not result['roundtrip']['passed'] or not result['stability']['passed']:
                    # Keep native truth and numeric errors in the terminal record/log.
                    # Never accept an unstable or missing grasp to obtain a score.
                    details = {}
                    for key in ('roundtrip', 'stability'):
                        part = result[key]
                        details[key] = {k: part[k] for k in
                            ('passed', 'truth', 'expected_truth', 'pose_errors') if k in part}
                        if 'state_fields' in part:
                            details[key]['state_fields_passed'] = part['state_fields']['passed']
                    raise InvalidStageState('native capture restore or stability failed: '+
                                            json.dumps(details, sort_keys=True))
                return dict(result,expert_replay_verified=False)
        store=DirectSceneStore(resolved['root'],og.sim,env,robot,identity)
        for entry in bundle['entries'].values():
            entry['identity']=identity
    elif bundle['protocol']==OFFICIAL_SCENE_PROTOCOL:
        store=OfficialSceneStore(resolved['root']/'snapshots',og.sim,env,robot,identity)
    else:
        store=NativeStateStore(resolved['root']/'snapshots',og.sim,robot,identity)
    snapshots={row['state_ref']:bundle['entries'][oid] for oid,row in resolved['available' if direct else 'certified'].items()}
    predicates=Task40Predicates(env.scene,robot,bundle['goals'])
    cfg=OmegaConf.create(dict(num_envs=1,env_wrapper={},policy_name='websocket',
        task=dict(name='make_microwave_popcorn'),write_video=any(u.get('video_ref') for u in plan['units']),
        model={'_target_':'omnigibson.eval.policies.WebsocketPolicy','host':spec['host'],
               'port':spec['port'],'action_chunk_size':0}))
    base_link_mass = float(getattr(og_evaluator, 'EVAL_BASE_LINK_MASS', EVAL_BASE_LINK_MASS))
    head_horizontal_aperture = float(getattr(og_evaluator, 'EVAL_HEAD_HORIZONTAL_APERTURE', EVAL_HEAD_HORIZONTAL_APERTURE))
    RawEvaluator = make_raw_evaluator_class(
        BatchedEvaluator,
        env=env,
        robot=robot,
        roles=roles,
        sim=og.sim,
        base_link_mass=base_link_mass,
        head_horizontal_aperture=head_horizontal_aperture,
    )
    stopped=False
    def stop(signum,frame):
        nonlocal stopped
        stopped=True
    if mux:
        from omnigibson.eval.policies import WebsocketPolicy
        from .evaluator import install_action_mux_client_contract
        install_action_mux_client_contract(WebsocketPolicy)
    with RawEvaluator(cfg) as evaluator:
        applied_eval_settings = dict(evaluator.robot_eval_settings)
        (output / 'robot_eval_settings.json').write_text(
            json.dumps(applied_eval_settings, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        print("STAGE_ROBOT_EVAL_SETTINGS " + json.dumps(applied_eval_settings, sort_keys=True), flush=True)
        signal.signal(signal.SIGINT,stop)
        signal.signal(signal.SIGTERM,stop)
        from benchmarks.b1k2026.simulation.semantic_trace import physical_observation
        from .target_mask_capture import TargetMaskCapture, NOTE, MAX_SAMPLES as TARGET_CAP
        target_capture=None
        native_masks=None
        if native_capture:
            try:
                from .target_mask_capture import StageInstanceMasks
                native_masks=StageInstanceMasks(robot)
            except Exception as error:
                print("NATIVE_TARGET_MASK_UNAVAILABLE "+type(error).__name__,flush=True)
        if job.get('notes')==NOTE:
            if not bound or job.get('engineering_smoke') is not True or not measure_target_stage(plan):
                raise ValueError('target mask pilot requires independent bound grasp engineering job')
            target_capture=TargetMaskCapture(robot,predicates,output)
        # Explicit video-only requests retain actual joint/action evidence,
        # but do not calculate expensive per-tick spatial truth.
        quick_video = (job.get("request", {}).get("native_diagnostics") is False
                       and not native_capture and not bound
                       and not job.get("engineering_smoke"))
        video_stride = max(1, int(spec.get("video_steps_per_render", 6))) if quick_video and not anchor_mode else 1
        trace_stride = min(8, video_stride) if quick_video else 1
        trace=None
        control_tick=0
        last_report=0.0
        unit_started=0.0
        grasp_events={}
        previous_gripper={}
        measure_grasp = not quick_video and plan['selection']['stage_ids'] == ['task040_1967bff4ce71']
        def record_event(event,**data):
            nonlocal control_tick,last_report
            if event=='step':
                control_tick+=1
                now=time.monotonic()
                if now-last_report>=10:
                    timing={k: round(v[1]/v[0],4) for k,v in backend.timing.items() if v[0]}
                    print("STAGE_PROGRESS "+json.dumps(dict(tick=control_tick,elapsed_s=round(now-unit_started,1),mean_seconds=timing)),flush=True)
                    last_report=now
            elif event in ('unit_start','restored','policy_reset','backend_error','unit_stop'):
                print("STAGE_MILESTONE "+json.dumps(dict(event=event,tick=control_tick,elapsed_s=round(time.monotonic()-unit_started,1))),flush=True)
            row=dict(event=event,control_tick=control_tick,monotonic_s=time.monotonic(),**data)
            if event=='restored':
                try:
                    row['robot_eval_settings']=read_robot_eval_settings(
                        robot,applied_eval_settings['head_camera_sensor'])
                except Exception as error:
                    row['robot_eval_settings_error']=type(error).__name__
            if event=='restored' or (event=='step' and (control_tick==1 or control_tick%trace_stride==0)):
                row['physical_state']=physical_observation(env,control_tick)
            if not quick_video and event in ('restored','step'):
                # Optional diagnostic truth must not invalidate a native rollout.
                try:
                    from .spatial_truth import robot_spatial,task40_targets,stage_target
                    spatial=robot_spatial(robot)
                    targets=task40_targets(env.scene)
                    spatial["targets"]=targets
                    spatial["stage_target"]=stage_target(getattr(backend,"active_stage",None),targets)
                    row["spatial_truth"]=spatial
                except Exception as error:
                    row["spatial_truth_error"]=type(error).__name__
                if measure_grasp:
                    row['grasp_kinematics']=grasp_kinematics(robot,row['physical_state'])
                    update_grasp_events(grasp_events,previous_gripper,row['grasp_kinematics'],control_tick)
            # Sample interaction evidence on the already-recorded physical ticks,
            # including quick video. Never add a simulation step or policy input.
            if "physical_state" in row:
                try:
                    from .spatial_truth import task40_interaction,task40_targets,robot_spatial,runtime_joint_names,robot_contacts
                    spatial=row.setdefault("spatial_truth",{})
                    if not spatial.get("eef_poses"):spatial.update(robot_spatial(robot))
                    if not spatial.get("targets"):spatial["targets"]=task40_targets(env.scene)
                    spatial["task40_interaction"]=task40_interaction(robot,predicates.objects,None)
                    if control_tick<=1 or control_tick%6==0 or quick_video:spatial["contacts"]=robot_contacts(robot)
                    if event=="restored":
                        names=runtime_joint_names(robot)
                        if names is not None:spatial["joint_names"]=names
                except Exception as error:
                    row["interaction_truth_error"]=type(error).__name__
            if event=='decision_observation' and target_capture is not None:
                row['target_mask_receipt']=target_capture.capture(data['request'])
            trace.write(json.dumps(row,allow_nan=False)+'\n')
            trace.flush()
            # Native step is after _apply_actions (including K16 confirmed ACK).
            # A restore, reset, inference or physical-only tick never marks warm.
            emit_native_stage_warm_marker(event,control_tick)
        backend=IsaacStageBackend(evaluator,store,snapshots,predicates,require_certified=not direct,
            task_prompt=plan['task_prompt'],render=og.sim.render,
            cancelled=lambda:stopped,record_event=record_event,video_stride=video_stride)
        if anchor_mode:
            if not direct or plan['door_completion']['start_frame']!=780:
                raise ValueError('real anchor requires original f780 native reference')
            doors=[v for v in bundle['entries'].values() if v['source']['stage_id']==DOOR_OPEN_STAGE]
            if len(doors)!=1 or doors[0]['state_sha256']!=plan['door_completion']['start_sha256']:
                raise ValueError('real anchor target identity missing')
            backend.real_anchor_target=dict(doors[0]['pose_inventory']['objects'][robot.name],
                source_sha256=doors[0]['state_sha256'],source_frame=780)
            backend.real_anchor_output=output.resolve(strict=True)
            backend.verify_real_anchor_policy=lambda:backend._call(verify_base_pose_policy,binding['policy_identity'],ROOT,identity=real_anchor_policy_identity)
            backend.reseed_real_anchor=seed_everything
        state=evaluator.instance_eval_states[0]
        active_unit=None
        if chunk:
            from benchmarks.b1k2026.inference.stage_chunk_ack import install_stage_chunk_ack_client
            from benchmarks.b1k2026.task40_controls import controls
            chunk_terminal=install_stage_chunk_ack_client(evaluator, output, lambda:active_unit, lambda:control_tick,
                full_controls=controls(binding['policy_identity']), independent=True,bind_unit='source_parts' in artifact_plan)
        if mux:
            install_stage_action_mux_receipts(evaluator, robot, output,
                lambda: active_unit, lambda: control_tick)
        # The TE worker supplies one current action. Compare the two policies
        # at the same clock, after decoding and before native actuation.
        controller = None
        feedback_stats = {}
        if feedback:
            from .recovery_controller import RecoveryController
            if abs(float(og.sim.get_sim_step_dt()) - 1/30) > 1e-7:
                raise ValueError("recovery requires the 30 Hz R1Pro controller")
            controller = RecoveryController.from_robot(robot, enabled=feedback=="feedback-v1", dt=1/30)
            native_step = backend.step
            def feedback_step(action):
                corrected, info = controller.step(action, robot)
                feedback_stats["ticks"] += 1
                for key in ("applied", "bounded", "updated"):
                    feedback_stats[key] += int(bool(info.get(key)))
                if "elapsed_ms" in info:
                    feedback_stats["time_ms"] += info["elapsed_ms"]
                if feedback_stats["ticks"] == 1:
                    print("RECOVERY_ACTIVE", feedback, "K=1", flush=True)
                record_event("recovery", mode=feedback, **info)
                return native_step(corrected)
            backend.step = feedback_step
        native_journal=None
        if native_capture:
            from .native_diagnostic_client import Journal
            policy=evaluator.policy
            original_forward=policy.forward
            def native_forward(*args,**kwargs):
                if native_journal is None:return original_forward(*args,**kwargs)
                return native_journal.forward(policy,original_forward,control_tick,*args,**kwargs)
            policy.forward=native_forward
        if bound:
            from .bound_stage_client import tagged_forward
            policy=evaluator.policy
            original_forward=policy.forward
            def forward(obs,*args,**kwargs):
                if active_unit is None:
                    raise ValueError('no active registered diagnostic unit')
                if target_capture is not None and target_capture.count>=TARGET_CAP:
                    return original_forward(obs,*args,**kwargs)
                if control_tick % bound['stride'] != 0:
                    return original_forward(obs,*args,**kwargs)
                if control_tick // bound['stride'] >= bound['max_samples']:
                    raise ValueError('diagnostic sample cap exceeded')
                frozen=plan['units'][0]
                identity=dict(job_id=job['job_id'],unit_id=active_unit['unit_id'],
                    attempt=active_unit['attempt'],
                    attempt_index=active_unit['attempt']-frozen['attempt']+1,
                    seed=active_unit['seed'],source_episode_id=active_unit['source_episode_id'],
                    checkpoint_sha256=plan['checkpoint_sha256'],control_tick=control_tick)
                return tagged_forward(policy,original_forward,obs,identity,record_event,*args,**kwargs)
            policy.forward=forward
        def initialize(unit):
            nonlocal trace,control_tick,active_unit,native_journal,last_report,unit_started
            active_unit=unit
            if controller is not None:
                controller.reset()
                feedback_stats.update(ticks=0, applied=0, bounded=0, updated=0, time_ms=0.)
            backend.active_stage=None
            backend.door_condition=unit.get('door_condition')
            native_journal=None
            if native_capture:
                try:
                    frozen=next(u for u in plan['units'] if u['unit_id']==unit['unit_id'])
                    native_journal=Journal(output,job['job_id'],unit['unit_id'],
                        unit['attempt']-frozen['attempt']+1,plan['checkpoint_sha256'],native_capture)
                    if native_masks is not None:
                        native_journal.mask_capture=lambda req:native_masks.capture(req,backend.active_stage)
                except Exception as error:
                    print('NATIVE_DIAGNOSTIC_JOURNAL_UNAVAILABLE '+type(error).__name__,flush=True)
            seed_everything(unit['seed'])
            control_tick=0
            unit_started=last_report=time.monotonic()
            grasp_events.clear()
            previous_gripper.clear()
            progress=output/'progress'
            progress.mkdir(exist_ok=True)
            # Preserve an interrupted attempt separately; it is not a terminal
            # unit and resume begins from its certified snapshot, with reset policy.
            trace_path=progress/(unit.get('attempt_artifact_id',unit['unit_id'])+'.jsonl')
            if anchor_mode and (trace_path.exists() or (output/"anchors"/unit["unit_id"]).exists()):
                raise ValueError("real anchor refuses to replay a prior or interrupted attempt")
            if chunk:
                prior=output/'stage_chunk_applied'/(trace_path.stem+'.jsonl')
                if prior.exists() or trace_path.exists():
                    raise ValueError("K16 refuses an existing attempt: no replay after uncertain application")
            if mux:
                from .action_mux_client import archive_action_mux_attempt
                archive_action_mux_attempt(output, trace_path.stem)
            if trace_path.exists():
                import uuid
                interrupted=output/'interrupted'
                interrupted.mkdir(exist_ok=True)
                trace_path.rename(interrupted/(trace_path.stem+'-'+uuid.uuid4().hex+'.jsonl'))
            trace=trace_path.open('x',encoding='utf-8')
            record_event('unit_start',unit_id=unit['unit_id'],seed=unit['seed'],
                attempt=unit['attempt'],environment=output.name,door_condition=unit.get('door_condition'),
                trace_stride=trace_stride,video_stride=video_stride,quick_video=quick_video,
                checkpoint_sha256=plan['checkpoint_sha256'],policy_host=spec['host'],
                policy_port=spec['port'],action_source='model_prediction',
                head_horizontal_aperture=applied_eval_settings['head_horizontal_aperture'],
                base_footprint_link_mass=applied_eval_settings['base_footprint_link_mass'],
                robot_eval_settings=applied_eval_settings)
            state.instance_id=unit['source_episode_id']
            state.active=True
            if unit.get('video_ref'):
                path=output/unit['video_ref']
                path.parent.mkdir(exist_ok=True)
                if path.is_symlink():
                    raise ValueError('invalid diagnostic video path')
                if path.exists():
                    import uuid
                    interrupted=output/'interrupted'
                    interrupted.mkdir(exist_ok=True)
                    path.rename(interrupted/(path.stem+'-'+uuid.uuid4().hex+path.suffix))
                evaluator._set_video_writer(state,create_video_writer(
                    fpath=str(path),resolution=(448,672),rate=int(spec.get("video_fps",20)) if quick_video and not anchor_mode else 30))
        def finalize(unit):
            nonlocal trace,active_unit,native_journal
            try:
                evaluator._set_video_writer(state,None)
            finally:
                if trace is not None:
                    if measure_grasp:
                        record_event('grasp_event_summary',events=grasp_events,
                            approach_definition='first eef within 0.10m of bag origin',
                            closing_definition='first mean finger q decrease >=0.0001 from preceding control tick',
                            missing_events='not observed; never substitute a zero error')
                    extra={}
                    if native_journal is not None:
                        try:extra['native_capture_journal']=native_journal.finish()
                        except Exception:pass
                    native_journal=None
                    if controller is not None:
                        extra["recovery_summary"] = dict(feedback_stats, mode=feedback, horizon=1)
                        print("RECOVERY_SUMMARY "+json.dumps(extra["recovery_summary"]), flush=True)
                    record_event('unit_stop',paused=stopped,**extra)
                    trace.close()
                    trace=None
                active_unit=None
        try:
            def _unit_eval_metadata(_unit):
                live = read_robot_eval_settings(robot, applied_eval_settings['head_camera_sensor'])
                extra={}
                if chunk:
                    receipt=chunk_terminal(_unit)
                    if 'source_parts' in artifact_plan:
                        receipt.update(unit_id=_unit['unit_id'],source_episode_id=_unit['source_episode_id'],
                            seed=_unit['seed'],state_ref=_unit['state_ref'],attempt=_unit['attempt'])
                    extra["stage_chunk_receipt"]=receipt
                    if not receipt["complete"]:
                        extra.update(valid=False,sequence_success=False,invalid_reason="incomplete native K16 application evidence")
                return dict(
                    **extra,
                    head_horizontal_aperture=live['head_horizontal_aperture'],
                    base_footprint_link_mass=live['base_footprint_link_mass'],
                    robot_eval_settings=dict(applied_eval_settings, **live),
                    **(base_pose_terminal_policy_metadata(binding['policy_identity'],ROOT) if pose is not None else {}),
                )
            summary=execute_stage_plan(output,artifact_plan,backend,source_part=spec.get('source_part'),initialize_unit=initialize,
                        finalize_unit=finalize,cancelled=lambda:stopped,
                        record_extra=_unit_eval_metadata)
        except KeyboardInterrupt:
            return 130
        finally:
            if target_capture is not None:
                target_capture.close()
            if native_masks is not None:
                native_masks.close()
    return 130 if stopped else 0 if summary['remaining_units']==0 else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    return run(json.loads(a.spec.read_text()),a.output.resolve(strict=True))


if __name__=='__main__':
    raise SystemExit(main())
