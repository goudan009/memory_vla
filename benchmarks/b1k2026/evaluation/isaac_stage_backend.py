"""Stage runner adapter over the pinned, existing single-env BatchedEvaluator.

No simulator launch, policy replacement, private task-step mutation or official
result writer. A native restoration receipt and the original task prompt are
required. Multi-env stage restore and skill language remain unverified.
"""
from .stage_runner import InvalidStageState


# Diagnostic completion, deliberately separate from the official task's
# permissive Open boolean. Do not alter native full-task metrics.
DOOR_OPEN_STAGE = "task040_8f4e844fcf43"
DOOR_CLOSE_STAGE = "task040_ffd654eaff30"
DOOR_OPEN_FRACTION = 0.90
DOOR_CLOSED_FRACTION = 0.05
DOOR_HOLD_TICKS = 15  # 0.5 s at the pinned 30 Hz control rate.


def door_open_fraction(position, lower, upper, direction):
    import math
    if direction not in (-1, 1) or not all(math.isfinite(x) for x in (position, lower, upper)) or upper <= lower:
        raise InvalidStageState("invalid microwave door hinge limits/direction")
    closed, opened = (lower, upper) if direction == 1 else (upper, lower)
    return (position - closed) / (opened - closed)


def microwave_door_readback(microwave):
    # Same asset metadata / direction resolver as Open in the pinned
    # BEHAVIOR revision, but use actual measured hinge position.
    from omnigibson.object_states.open_state import _get_relevant_joints
    from omnigibson.utils.constants import JointType
    both_sides, joints, directions = _get_relevant_joints(microwave)
    if both_sides or len(joints) != 1 or len(directions) != 1 or joints[0].joint_type != JointType.JOINT_REVOLUTE:
        raise InvalidStageState("Task40 microwave requires one unambiguous openable revolute joint")
    joint = joints[0]
    pos = joint.get_state()[0]
    if pos.numel() != 1:
        raise InvalidStageState("Task40 microwave hinge must have one DOF")
    angle, lower, upper = float(pos.item()), float(joint.lower_limit), float(joint.upper_limit)
    return dict(angle_rad=angle, lower_rad=lower, upper_rad=upper,
                direction=int(directions[0]), fraction=door_open_fraction(angle, lower, upper, directions[0]))


def door_goal(stage_id, truth, fraction, *, angle_rad=None, completion=None):
    if stage_id == DOOR_OPEN_STAGE and completion is not None:
        import math
        target, start, tol = (completion[k] for k in ("target_rad","start_rad","tolerance_rad"))
        if angle_rad is None or not math.isfinite(angle_rad) or abs(target-start)<=tol:
            raise InvalidStageState("invalid recorded door target/readback")
        direction = 1 if target>start else -1
        threshold = target - direction*tol
        reached = angle_rad >= threshold if direction > 0 else angle_rad <= threshold
        return truth["open"] and reached
    if stage_id == DOOR_OPEN_STAGE:
        return truth["open"] and fraction >= DOOR_OPEN_FRACTION
    if stage_id == DOOR_CLOSE_STAGE:
        return (not truth["open"] and fraction <= DOOR_CLOSED_FRACTION
                and truth["inside"] and not truth["held"])
    raise ValueError("not a door manipulation stage")


def rgb_fingerprints(observation):
    """Identify the actual camera buffers read at the restoration boundary."""
    import hashlib
    return {key: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for key, value in observation.items() if key.endswith('::rgb')}



def apply_door_condition(store, predicates, entry, condition):
    """Change only the microwave articulation before the first policy observation.

    Reject an unintended change to scene or robot pose, or other task truths.
    Open controls use the unchanged captured open state. This is a diagnostic
    intervention, not a claim of an expert-certified counterfactual.
    """
    from benchmarks.b1k2026.simulation.official_replay import pose_inventory, pose_errors
    if condition not in ('open', 'closed') or entry['source']['stage_id']!='task040_1967bff4ce71':
        raise InvalidStageState('unsupported door intervention')
    scene, robot = store.env.scene, store.robot
    microwave = predicates.objects['microwave']
    door = microwave.states[predicates.states[0]]
    before = store.observe(entry)
    pose_before = pose_inventory(scene, robot)
    joints_before = microwave.get_joint_positions().detach().cpu().tolist()
    if not before['open'] or not before['on_bar'] or before['held'] or before['inside'] or before['toggled_on'] or before['grasp_unknown']:
        raise InvalidStageState('intervention requires captured open-door grasp starting state')
    if condition == 'closed':
        if not door.set_value(False):
            raise InvalidStageState('native microwave close operation failed')
        for obj in scene.objects:
            obj.clear_states_cache()
    after = store.observe(entry)
    pose_after = pose_inventory(scene, robot)
    joints_after = microwave.get_joint_positions().detach().cpu().tolist()
    errors = pose_errors(pose_before, pose_after)
    # 5 mm max component displacement, 5e-3 rad robot-joint drift,
    # 5e-3 quaternion component difference. No other scene mutation allowed.
    if any(not 0 <= v <= 0.005 for v in errors.values()):
        raise InvalidStageState('door intervention changed robot or scene pose')
    if after['open'] != (condition=='open') or any(
            after[k]!=before[k] for k in before if k!='open'):
        raise InvalidStageState('door condition or independent task truths changed unexpectedly')
    if len(joints_before)!=len(joints_after) or not joints_before:
        raise InvalidStageState('missing microwave articulation readback')
    import math
    if not all(math.isfinite(x) for x in joints_before+joints_after):
        raise InvalidStageState('nonfinite microwave articulation')
    delta=max(abs(a-b) for a,b in zip(joints_before,joints_after))
    if condition=='closed' and delta < 0.01:
        raise InvalidStageState('closed door truth without articulation change')
    return dict(condition=condition,truth_before=before,truth_after=after,
        microwave_joint_before=joints_before,microwave_joint_after=joints_after,
        pose_errors=errors,pose_tolerance=0.005,expert_replay_verified=False)

class StageGripperIntervention:
    """One bounded open-gripper diagnostic, reset per independent stage unit.

    Empty-retry uses only measured finger openings, known stage, and the
    model's command. Oracle release additionally uses privileged native door
    angle/current microwave grasp; neither sends truth into policy input.
    """
    def __init__(self, config):
        from .stage_runner import validate_stage_gripper_intervention
        self.config = validate_stage_gripper_intervention(config)
        self.saw_open = False
        self.closed_streak = 0
        self.fired = False
        self.returned = False
        self.remaining = 0
        self.unknown_reported = False

    def decide(self, action, measurement):
        import math
        mode = self.config["mode"]
        fingers = measurement.get("right_fingers_m")
        measured = (isinstance(fingers, (list, tuple)) and len(fingers) == 2
                    and all(type(x) in (int, float) and math.isfinite(x) and -0.001 <= x <= 0.051 for x in fingers))
        width = sum(max(0., x) for x in fingers) if measured else None
        event = None
        request = float(action[22])
        angle = measurement.get("opened_angle_deg")
        held = measurement.get("microwave_held_right")
        available = measured and (mode != "oracle_release" or
            (type(angle) in (int, float) and math.isfinite(angle) and type(held) is bool))
        if not self.fired and available:
            if width > 0.02:
                self.saw_open = True
            if mode == "empty_retry":
                # Champion-like measured-empty candidate, not proof of grasp
                # failure. Never infer empty from unknown state. No GT gate.
                self.closed_streak = self.closed_streak + 1 if self.saw_open and width < 0.001 and request <= 0 else 0
                trigger = self.closed_streak >= 3
            else:
                # Explicit positive native grasp state, not proximity or an
                # angle alone. Leave an already normal model release alone.
                trigger = held is True and angle >= self.config["release_angle_deg"] and request <= 0
            if trigger:
                self.fired = True
                self.remaining = self.config["hold_ticks"]
        elif not self.fired:
            self.closed_streak = 0
            if not self.unknown_reported:
                self.unknown_reported = True
                event = dict(mode=mode, status="measurement_unknown", privileged_truth=mode == "oracle_release")
        if self.remaining:
            first = self.remaining == self.config["hold_ticks"]
            self.remaining -= 1
            result = action.clone()
            result[22] = 1.0
            event = dict(mode=mode, status="trigger" if first else "hold",
                privileged_truth=mode == "oracle_release", original_gripper=request,
                final_gripper=1.0, right_fingers_m=list(fingers) if measured else None,
                right_width_m=width, opened_angle_deg=angle, microwave_held_right=held,
                remaining_ticks=self.remaining)
            return result, event
        if self.fired and not self.returned:
            self.returned = True
            event = dict(mode=mode, status="return_model", privileged_truth=mode == "oracle_release",
                original_gripper=request, final_gripper=request, right_width_m=width,
                remaining_ticks=0)
        return action, event


def apply_stage_base_pose(store, predicates, config):
    """Single certified restore, pose setter, then four observed physical ticks.

    No nested simulator load: the pinned macro particle read/write convention
    is not identity preserving. This measures a bounded opening diagnostic,
    not full-scene dynamic equivalence or a continuous collision certificate.
    """
    from copy import deepcopy
    import json
    import math
    import torch
    from omnigibson.controllers.controller_view import ControllerView
    from omnigibson.systems.macro_particle_system import MacroPhysicalParticleSystem
    from benchmarks.b1k2026.simulation.official_replay import pose_inventory, pose_errors
    from benchmarks.b1k2026.simulation.official_stage_store import state_fields
    from benchmarks.b1k2026.simulation.stage_states import compare_state
    from .spatial_truth import robot_contacts
    robot, sim, scene = store.robot, store.sim, store.env.scene
    if robot is not predicates.robot or store.env.robots[0][0] is not robot:
        raise InvalidStageState('base pose robot handle mismatch')
    dt = dict(control=sim.get_sim_step_dt(), physics=sim.get_physics_dt(), render=sim.get_rendering_dt())
    if any(not math.isfinite(dt[k]) or abs(dt[k]-v) > 1e-9 for k,v in
           (('control',1/30),('physics',1/120),('render',1/30))):
        raise InvalidStageState('base pose requires native 30Hz/120Hz time convention')

    def fields():
        saved = sim.save()
        if not saved or len(saved) != 1:
            raise InvalidStageState('base pose native state unavailable')
        state = state_fields(json.loads(saved[0]), robot.name)
        # Base-only position and AABB must change; velocities, remaining
        # joints (checked below), controllers, constraints and systems must not.
        state['objects'][robot.name].pop('joint_pos', None)
        state['objects'][robot.name].pop('non_kin', None)
        return state

    def contacts():
        value = robot_contacts(robot)
        if value.get('available') is not True:
            raise InvalidStageState('base pose contact readback unknown')
        return value

    def non_ground(value):
        return {(r['robot_link'], r['other_link'], r['kind']) for r in value['pairs'] if r['kind'] != 'ground'}

    def truth():
        refs = [k for k, v in predicates.goals.items() if v['stage_id'] == DOOR_OPEN_STAGE]
        if len(refs) != 1:
            raise InvalidStageState('base pose opening truth reference missing')
        value = predicates.truth(refs[0])
        if any(type(value.get(k)) is not bool for k in ('open', 'held', 'inside', 'on_bar', 'toggled_on')):
            raise InvalidStageState('base pose initial/final truth unknown')
        reading = microwave_door_readback(predicates.objects['microwave'])
        return dict(value, door_angle_rad=reading['angle_rad'])

    before = pose_inventory(scene, robot)
    q_before = robot.get_joint_positions().detach().clone()
    base_indices = robot.base_idx.detach().cpu().tolist()
    if (tuple(q_before.shape) != (28,) or len(base_indices) != 6
            or len(set(base_indices)) != 6 or any(type(i) is not int or not 0 <= i < 28 for i in base_indices)):
        raise InvalidStageState('base pose requires R1Pro 28D / six virtual base joints')
    original_fields = fields()
    original_contacts = contacts()
    original_truth = truth()
    p, q = (x.detach().clone() for x in robot.get_position_orientation(frame='world'))
    if (tuple(p.shape)!=(3,) or tuple(q.shape)!=(4,) or not torch.isfinite(p).all()
            or not torch.isfinite(q).all() or abs(float(torch.linalg.vector_norm(q))-1.)>1e-4):
        raise InvalidStageState('base pose invalid world pose')
    controller_start = {name: deepcopy(ControllerView.dump_state(*binding))
                        for name,binding in robot.controllers.items()}
    evidence = dict(protocol='base-pose-engineering-v3', particle_contact_isolation='unknown',
        interpretation='exploratory_sampled_opening_initialization',
        solver_rng_equivalence_verified=False, reference_physics_steps=0,
        particle_samples=[], propagation_checks=[])

    def reject(message):
        exc = InvalidStageState(message)
        exc.base_pose_receipt = deepcopy(evidence)
        raise exc

    # Only the registered macro-physical popcorn system has an exception
    # for *dynamic* fields after stepping; unknown systems remain strict.
    motion_keys = ('positions','orientations','lin_velocities','ang_velocities')
    try:
        system = scene.active_systems['popcorn']
        if not isinstance(system, MacroPhysicalParticleSystem) or system.name!='popcorn':
            raise ValueError('unverified popcorn system type')
        ids = sorted(int(i) for i in system.particle_idns)
        if not ids or len(set(ids)) != len(ids) or len(ids) != system.n_particles:
            raise ValueError('invalid popcorn identity/count')
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        reject('base pose popcorn identity unavailable: '+str(exc))
    evidence['particle_identity'] = dict(name='popcorn', n_particles=len(ids), ids=ids)

    def sample_particles(label, snapshot):
        # Native scale bounds multiply the template; saved particle scales
        # include the template. Compare metadata only against its own history.
        # An AABB membership change is not contact with a rigid task object.
        try:
            raw=snapshot['system_registry']['popcorn']
            if (scene.active_systems['popcorn'] is not system or type(raw.get('n_particles')) is not int
                    or raw['n_particles']!=len(ids) or system.n_particles!=len(ids)
                    or sorted(int(i) for i in system.particle_idns)!=ids):
                reject(f'base pose popcorn identity/count changed at sample {label}')
            if type(raw.get('particle_counter')) is not int or raw['particle_counter']<0:
                reject(f'base pose popcorn particle_counter unknown at sample {label}')
            def array(key,shape):
                try:
                    arr=torch.as_tensor(raw[key],dtype=torch.float64)
                except (ValueError,KeyError,TypeError,RuntimeError) as exc:
                    reject(f'base pose popcorn {key} unreadable at sample {label}: {exc}')
                if tuple(arr.shape)!=shape or not torch.isfinite(arr).all():
                    reject(f'base pose popcorn {key} invalid at sample {label}: '
                           f'shape={tuple(arr.shape)} expected={shape} finite={bool(torch.isfinite(arr).all())}')
                return arr
            mn,mx=(array(k,(3,)) for k in ('min_scale','max_scale'))
            if not ((mn>0) & (mn<=mx)).all() or not (array('scales',(len(ids),3))>0).all():
                reject(f'base pose popcorn scale metadata nonpositive or bounds reversed at sample {label}')
            for key,width in zip(motion_keys,(3,4,3,3)):
                arr=array(key,(len(ids),width))
                if key=='orientations' and ((torch.linalg.vector_norm(arr,dim=1)-1).abs()>1e-3).any():
                    reject(f'base pose popcorn non-unit quaternion at sample {label}')
            evidence['particle_samples'].append(dict(sample=label,particle_count=len(ids),
                dynamics={k:deepcopy(raw[k]) for k in motion_keys}))
        except InvalidStageState:
            raise
        except (AttributeError, KeyError, ValueError, TypeError, RuntimeError) as exc:
            reject(f'base pose popcorn snapshot unknown at sample {label}: {exc}')

    sample_particles('before',original_fields)

    def guarded_fields(origin, current, tick):
        # Dynamics differ after a real physics step. Keep every non-dynamic
        # field, exact particle metadata, and independently bound velocity
        # effects in physical joint displacement units, not a mixed-unit atol.
        a,b=deepcopy(origin),deepcopy(current)
        a_pop,b_pop=a['system_registry']['popcorn'],b['system_registry']['popcorn']
        for k in motion_keys:
            a_pop.pop(k); b_pop.pop(k)
        meta=compare_state(a_pop,b_pop,atol=0.)
        va=torch.as_tensor(a['objects'][robot.name].pop('joint_vel'),dtype=torch.float64)
        vb=torch.as_tensor(b['objects'][robot.name].pop('joint_vel'),dtype=torch.float64)
        if (va.shape!=(28,) or vb.shape!=(28,) or not torch.isfinite(va).all() or not torch.isfinite(vb).all()):
            reject('base pose robot velocity unknown')
        projected=(va-vb).abs()*dt['physics']
        # Base must remain within the original tighter base position bound.
        limits=torch.full((28,),.003,dtype=torch.float64)
        limits[base_indices]=.001
        velocities=dict(base_indices=base_indices,before=va.tolist(),after=vb.tolist(),
            projected_step_delta=projected.tolist(),passed=bool((projected<=limits).all()))
        rings={}
        for group in ('gripper_left','gripper_right'):
            ag=a['controller_groups'].get(group,{}); bg=b['controller_groups'].get(group,{})
            af,bf=ag.pop('vel_filter',None),bg.pop('vel_filter',None)
            if not isinstance(af,dict) or not isinstance(bf,dict) or set(af)!=set(bf) or set(af)!={'past_samples','current_idx','fully_filled'}:
                reject('base pose gripper filter schema changed')
            old=torch.as_tensor(af['past_samples'],dtype=torch.float64)
            new=torch.as_tensor(bf['past_samples'],dtype=torch.float64)
            idx=af['current_idx']; fill=af['fully_filled']
            if (old.ndim!=2 or old.shape[0]!=5 or old.shape!=new.shape or not torch.isfinite(old).all()
                    or not torch.isfinite(new).all() or type(idx) is not int or not 0<=idx<5
                    or type(fill) is not bool or type(bf['current_idx']) is not int or type(bf['fully_filled']) is not bool):
                reject('base pose gripper filter state unknown')
            untouched=[i for i in range(5) if i not in {(idx+j)%5 for j in range(tick)}]
            ok= (bf['current_idx']==(idx+tick)%5 and bf['fully_filled']==(fill or idx+tick>=5)
                and torch.equal(old[untouched],new[untouched])
                and bool(((old-new).abs()*dt['physics']<=.003).all()))
            rings[group]=dict(before=af,after=bf,passed=ok)
        return compare_state(a,b,atol=.003),meta,velocities,rings

    def articulations(snapshot, observed):
        # Object root pose and Open() do not establish continuous door position.
        joints = {name: row['joint_pos'] for name, row in snapshot['objects'].items()
                  if name != robot.name and 'joint_pos' in row}
        hinge = observed.get('door_angle_rad')
        microwave = predicates.objects['microwave'].name
        if (not joints.get(microwave) or isinstance(hinge, bool)
                or not isinstance(hinge, (int, float)) or not math.isfinite(hinge)):
            reject('base pose protected articulation readback unavailable')
        return dict(task_object_joints=joints, microwave_hinge_rad=hinge)

    initial_joints = articulations(original_fields, original_truth)
    x,y,z,w = q.tolist()
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    target_p = p.clone()
    target_p[0] += math.cos(yaw)*config['forward_m'] - math.sin(yaw)*config['left_m']
    target_p[1] += math.sin(yaw)*config['forward_m'] + math.cos(yaw)*config['left_m']
    h = math.radians(config['yaw_deg'])/2
    s,c = math.sin(h),math.cos(h)
    target_q = q.new_tensor([c*x-s*y, c*y+s*x, c*z+s*w, c*w-s*z])
    # Zero also goes through this exact API and propagation/measurement path.
    robot.set_position_orientation(target_p, target_q, frame='world')
    # Native Robot.set_joint_positions(drive=False) resets ALL controller groups.
    # Restore only controller state, never reload the robot / undo the six DOFs.
    for name,binding in robot.controllers.items():
        ControllerView.load_state(*binding,deepcopy(controller_start[name]))
    immediate_fields=fields()
    sample_particles('immediate',immediate_fields)
    immediate=compare_state(original_fields,immediate_fields,atol=0.)
    stationary_indices = [i for i in range(28) if i not in base_indices]
    immediate_joint_error=float((robot.get_joint_positions()[stationary_indices]-q_before[stationary_indices]).abs().max())
    immediate_pose=pose_inventory(scene,robot)
    immediate_before=deepcopy(before)
    for inventory in (immediate_before,immediate_pose):
        inventory['objects'].pop(robot.name)
        inventory['robot_joints']=[inventory['robot_joints'][i] for i in stationary_indices]
    immediate_errors=pose_errors(immediate_before,immediate_pose)
    evidence.update(immediate_state_fields=immediate,immediate_joint_error_rad=immediate_joint_error,
        immediate_pose_errors=immediate_errors)
    if (not immediate['passed'] or not math.isfinite(immediate_joint_error) or immediate_joint_error!=0.
            or any(not math.isfinite(v) or v!=0. for v in immediate_errors.values())):
        reject('base pose immediate non-base preservation failed')
    contact_ticks=[]
    evidence['contact_ticks']=contact_ticks
    for tick in range(1,5):
        sim.step_physics()
        for obj in scene.objects:
            obj.clear_states_cache()
        try:
            current_contacts=contacts()
        except InvalidStageState as exc:
            reject(str(exc))
        introduced=sorted(non_ground(current_contacts)-non_ground(original_contacts))
        contact_ticks.append(dict(tick=tick,contacts=current_contacts,introduced_non_ground_contacts=introduced))
        if introduced:
            reject('base pose reported contact during intervention propagation')
        final_fields=fields()
        sample_particles(tick,final_fields)
        final_truth=truth()
        final_joints=articulations(final_fields,final_truth)
        joint_guard=compare_state(initial_joints,final_joints,atol=.003)
        actual_p,actual_q=robot.get_position_orientation(frame='world')
        position_error=float((actual_p-target_p).abs().max())
        quaternion_error=min(float((actual_q-target_q).abs().max()),float((actual_q+target_q).abs().max()))
        after=pose_inventory(scene,robot)
        q_after=robot.get_joint_positions().detach()
        joint_error=float((q_after[stationary_indices]-q_before[stationary_indices]).abs().max())
        after['objects'].pop(robot.name)
        after['robot_joints']=q_after[stationary_indices].cpu().tolist()
        errors=pose_errors(immediate_before,after)
        preserved,meta,velocities,rings=guarded_fields(original_fields,final_fields,tick)
        check=dict(tick=tick,pose_errors=errors,position_error_m=position_error,
            quaternion_component_error=quaternion_error,nonbase_joint_max_error_rad=joint_error,
            articulations=joint_guard,state_fields=preserved,particle_metadata=meta,robot_velocity=velocities,
            gripper_filter=rings,truth=final_truth)
        evidence['propagation_checks'].append(check)
        if (not all(math.isfinite(v) and 0<=v<=.001 for v in (position_error,quaternion_error))
                or not math.isfinite(joint_error) or joint_error>.003
                or not all(math.isfinite(v) and 0<=v<=.003 for v in errors.values())
                or not joint_guard['passed'] or not meta['passed'] or not velocities['passed']
                or not all(v['passed'] for v in rings.values()) or not preserved['passed']
                or any(original_truth[k]!=final_truth[k] for k in ('open','held','inside','on_bar','toggled_on'))):
            reject('base pose single-restore protected state/collision gate failed')
    receipt = dict(evidence,config=config, coordinate_frame='restored_base_local_xy_world_z_yaw',
        initial_position=p.cpu().tolist(), initial_quaternion=q.cpu().tolist(),
        target_position=target_p.cpu().tolist(), target_quaternion=target_q.cpu().tolist(),
        actual_position=actual_p.detach().cpu().tolist(), actual_quaternion=actual_q.detach().cpu().tolist(),
        position_error_m=position_error, quaternion_component_error=quaternion_error,
        nonbase_joint_max_error_rad=joint_error, pose_errors=errors, initial_pose_errors=errors,state_fields=preserved,
        nonbase_joints_before=q_before[stationary_indices].cpu().tolist(),
        nonbase_joints_after=q_after[stationary_indices].cpu().tolist(),
        original_contacts=original_contacts, actual_contacts=current_contacts,
        contact_ticks=contact_ticks, initial_truth=original_truth, final_truth=final_truth,
        introduced_non_ground_contacts=introduced, collision_scope='no_new_reported_rigid_contact_pairs',
        physics_only_steps=4, total_initialization_physics_steps=4, control_steps=0, time_steps_s=dt,
        tolerances=dict(base_position_m=.001, quaternion_component=.001, preserved_state=.003))
    evidence.update(receipt)
    return receipt


class IsaacStageBackend:
    def __init__(self, evaluator, store, snapshots, predicates, *, task_prompt,
                 render, cancelled=lambda: False, record_event=lambda event, **data: None,
                 require_certified=True, video_stride=1):
        if evaluator.num_envs != 1 or not task_prompt:
            raise InvalidStageState('stage restore currently requires one isolated native environment')
        self.evaluator, self.store = evaluator, store
        self.snapshots, self.predicates = snapshots, predicates
        self.task_prompt, self.cancelled = task_prompt, cancelled
        self.record_event = record_event
        self.render = render
        self.require_certified = require_certified
        self.door_condition = None
        self.video_stride = max(1, int(video_stride))
        self.control_ticks = 0
        self.gripper_intervention = None
        self.gripper_intervention_receipts = []
        self.base_pose = None
        self.base_pose_receipt = None
        self.door_pose_outcome = {}
        self.timing = {key: [0, 0.0] for key in ("observe", "infer", "step")}

    def configure_base_pose(self, config):
        from .stage_runner import validate_stage_base_pose
        self.base_pose = validate_stage_base_pose(config, execution='independent', stage_ids=[DOOR_OPEN_STAGE])
        self.base_pose_receipt = None
        self.door_pose_outcome = dict(samples=[], peak_opened_angle_deg=None, final_opened_angle_deg=None,
            angle_ge_80_any=False, native_open_any=False, native_open_final=None,
            angle_ge_80_final=False, strict_instant_any=False)

    def configure_gripper_intervention(self, config):
        self.gripper_intervention = StageGripperIntervention(config) if config is not None else None
        self.gripper_intervention_receipts = []

    def _gripper_measurement(self):
        # Use the same verified 61-element native proprioception mapping as
        # the ordinary action-Mux post-step journal. Readback is never passed
        # to the model, and unknown fields never become false grasp evidence.
        import math
        result = {}
        robot = self.predicates.robot
        try:
            measured, _ = robot.get_proprioception()
            if measured.numel() == 61:
                fingers = measured.detach().cpu().reshape(-1)[49:51].tolist()
                if all(math.isfinite(x) and -0.001 <= x <= 0.051 for x in fingers):
                    result["right_fingers_m"] = fingers
        except (AttributeError, RuntimeError, ValueError, TypeError, KeyError):
            pass
        if self.gripper_intervention.config["mode"] == "oracle_release":
            try:
                from omnigibson.controllers.controller_base import IsGraspingState
                from .task40_predicates import read_candidate_grasps
                microwave = self.predicates.objects["microwave"]
                grasp = read_candidate_grasps(robot, microwave).get("right")
                result["microwave_held_right"] = (True if grasp == IsGraspingState.TRUE else
                    False if grasp == IsGraspingState.FALSE else None)
                reading = microwave_door_readback(microwave)
                result["opened_angle_deg"] = math.degrees(reading["fraction"] *
                    (reading["upper_rad"] - reading["lower_rad"]))
            except (ImportError, AttributeError, RuntimeError, ValueError, TypeError, KeyError):
                pass
        return result

    def _call(self, function, *args, **kwargs):
        if self.cancelled():
            raise KeyboardInterrupt('stage job paused')
        try:
            return function(*args, **kwargs)
        except InvalidStageState as exc:
            if hasattr(exc,'base_pose_receipt'):
                self.base_pose_receipt=exc.base_pose_receipt
            raise
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.record_event('backend_error', error=str(exc))
            raise InvalidStageState('native stage backend: '+str(exc)) from exc

    def _timed(self, name, function):
        import time
        start = time.monotonic()
        try:
            return self._call(function)
        finally:
            row = self.timing[name]
            row[0] += 1
            row[1] += time.monotonic() - start

    def restore(self, state_ref):
        def restore():
            self.control_ticks = 0
            for row in self.timing.values():
                row[:] = [0, 0.0]
            entry = self.snapshots[state_ref]
            if entry['state_ref'] != state_ref or (self.require_certified and entry.get('restore_verified') is not True):
                raise InvalidStageState('unverified or mismatched native state reference')
            # Public env.reset clears task termination/counters only at a unit
            # boundary. The complete native physical state is restored after it.
            self.evaluator.env.reset()
            receipt = self.store.restore(entry)
            if hasattr(self.store,'refresh_predicates'):
                self.predicates=self.store.refresh_predicates(self.predicates)
            if self.door_condition is not None:
                receipt=dict(receipt,door_intervention=apply_door_condition(self.store,self.predicates,entry,self.door_condition))
                self.record_event('door_intervention',**receipt['door_intervention'])
            if self.base_pose is not None:
                if self.door_condition is not None or self.gripper_intervention is not None:
                    raise InvalidStageState('base pose cannot combine interventions')
                reading = microwave_door_readback(self.predicates.objects['microwave'])
                goal = next(g for g in self.predicates.goals.values() if g['stage_id'] == DOOR_OPEN_STAGE)
                ref = next(k for k,g in self.predicates.goals.items() if g is goal)
                if (self.predicates.truth(ref)['open'] or
                        abs(reading['angle_rad']-goal['door_completion']['start_rad']) > .03):
                    raise InvalidStageState('base pose requires recorded closed-door start')
                self.base_pose_receipt = apply_stage_base_pose(self.store, self.predicates, self.base_pose)
                self.record_event('stage_base_pose', **self.base_pose_receipt)
            state = self.evaluator.instance_eval_states[0]
            for metric in state.metrics:
                metric.reset()
            before, _ = self.evaluator.env.get_obs()
            before_rgb = rgb_fingerprints(self.evaluator._preprocess_obs(before[0], state))
            # Native restore + physics-only stability checks do not refresh
            # renderer annotator buffers. Match the pinned evaluator's visual
            # refresh: render only, with no extra control or physics step.
            for _ in range(3):
                self.render()
            obs, _ = self.evaluator.env.get_obs()
            state.obs = self.evaluator._preprocess_obs(obs[0], state)
            if self.base_pose is not None:
                hashes = rgb_fingerprints(state.obs)
                if not hashes:
                    raise InvalidStageState('base pose camera readback unavailable after render')
                self.base_pose_receipt.update(render_steps=3, after_rgb_sha256=hashes)
            self.record_event('observation_refresh', render_steps=3,
                before_rgb_sha256=before_rgb, after_rgb_sha256=rgb_fingerprints(state.obs))
            self.record_event('restored', state_ref=state_ref, receipt=receipt)
        return self._call(restore)

    def reset_policy(self, prompt):
        if prompt != self.task_prompt:
            raise InvalidStageState('only the frozen original task prompt is verified')
        def reset():
            result = self.evaluator.policy.reset()
            self.record_event('policy_reset', prompt=prompt)
            return result
        return self._call(reset)

    def change_prompt(self, prompt):
        raise InvalidStageState('native skill language/buffer switching not verified')

    def observe(self):
        return self._timed("observe", self.evaluator._batch_obs)

    def infer_chunk(self, observation, prompt):
        def infer():
            import torch
            if prompt != self.task_prompt:
                raise InvalidStageState('native policy prompt mismatch')
            actions = self.evaluator.policy.forward(obs=observation)
            if isinstance(actions, torch.Tensor) and actions.ndim == 1:
                actions = actions.unsqueeze(0)
            if (not isinstance(actions, torch.Tensor) or tuple(actions.shape) != (1, 23)
                    or not torch.isfinite(actions).all()):
                raise InvalidStageState('expected one finite native R1Pro control action')
            self.record_event('model_action', action=actions[0].detach().cpu().tolist())
            from benchmarks.b1k2026.inference.action_safety import clamp_position_targets
            actions, clipped = clamp_position_targets(actions)
            self.record_event('action_safety_gate', clipped_values=clipped,
                              action=actions[0].detach().cpu().tolist())
            # Query on each control tick; the official policy owns temporal
            # ensembling/history. Never replay an inferred chunk as extra ticks.
            return [actions[0]]
        return self._timed("infer", infer)

    def step(self, action):
        def step():
            import torch
            if tuple(action.shape) != (23,) or not torch.isfinite(action).all():
                raise InvalidStageState('invalid R1Pro action')
            from benchmarks.b1k2026.inference.action_safety import clamp_position_targets
            event = None
            if self.gripper_intervention is not None:
                if getattr(self, "active_stage", None) != DOOR_OPEN_STAGE:
                    raise InvalidStageState("stage gripper intervention outside independent door opening")
                action_for_step, event = self.gripper_intervention.decide(action, self._gripper_measurement())
            else:
                action_for_step = action
            safe_action, clipped = clamp_position_targets(action_for_step)
            self.record_event('action_safety_gate', clipped_values=clipped,
                              action=safe_action.detach().cpu().tolist())
            terminated, truncated, _ = self.evaluator._apply_actions(safe_action.unsqueeze(0), [0])
            state = self.evaluator.instance_eval_states[0]
            self.control_ticks += 1
            if event is not None:
                # This receipt is emitted only after the native apply returned.
                # The existing step event retains the complete actual action.
                post = self._gripper_measurement()
                event = dict(event, applied_tick=self.control_ticks,
                    native_step_returned=True, actual_gripper=float(safe_action[22]),
                    post_right_fingers_m=post.get("right_fingers_m"))
                self.gripper_intervention_receipts.append(event)
                self.record_event("stage_gripper_intervention", **event)
            if getattr(self,'real_anchor_output',None) is not None:
                if state.video_writer is None:raise InvalidStageState('real anchor video writer unavailable')
                self._require_anchor_cameras(state.obs)
            if state.video_writer is not None and (self.control_ticks == 1 or self.control_ticks % self.video_stride == 0):
                self.evaluator._write_video(state)
            done = bool(terminated[0] or truncated[0])
            self.record_event('step', action=safe_action.detach().cpu().tolist(),
                              terminated=bool(terminated[0]), truncated=bool(truncated[0]))
            return done
        return self._timed("step", step)

    def navigation_window_readback(self, nav_ref):
        """Optional raw diagnostic readback; never supplied to policy/control."""
        def read():
            import math
            row = {}
            def observe(key,function):
                try:row[key]=function()
                except (AttributeError,ValueError,TypeError,KeyError,ImportError):
                    row[key]=None
            microwave=self.predicates.objects["microwave"]
            bag=self.predicates.objects["bag"]
            Open,Inside,_,ToggledOn=self.predicates.states
            try:
                from .task40_predicates import stage_goal
                truth=self.predicates.truth(nav_ref)
                row["strict_navigation"]=stage_goal(self.predicates.goals[nav_ref]["stage_id"],truth)
                row["held"]=truth["held"]
            except InvalidStageState as exc:
                if str(exc)!="unknown candidate-specific grasp truth":raise
                row["strict_navigation"]=row["held"]=None
            def state_bool(value):
                if type(value) is bool:return value
                if type(value).__module__=="numpy" and type(value).__name__ in ("bool","bool_"):return bool(value)
                return None
            observe("native_open",lambda:state_bool(microwave.states[Open].get_value()))
            observe("toggled_on",lambda:state_bool(microwave.states[ToggledOn].get_value()))
            observe("inside",lambda:state_bool(bag.states[Inside].get_value(microwave)))
            try:
                hinge=microwave_door_readback(microwave)
                row["raw_hinge_deg"]=math.degrees(hinge["angle_rad"])
                row["opening_deg"]=math.degrees(hinge["fraction"]*(hinge["upper_rad"]-hinge["lower_rad"]))
            except (InvalidStageState,AttributeError,ValueError,TypeError,KeyError,ImportError):
                row["raw_hinge_deg"]=row["opening_deg"]=None
            self.record_event("navigation_window_readback",**row)
            return row
        return self._call(read)

    def _require_anchor_cameras(self,obs):
        roles=self.evaluator.robot_camera_names
        if not isinstance(obs,dict) or any(role not in roles or roles[role]+'::rgb' not in obs
                for role in ('head','left_wrist','right_wrist')):
            raise InvalidStageState('real anchor required native RGB cameras unavailable')

    def real_anchor_readback(self, nav_ref, door_ref, command):
        """Actual native state only; never supplied to the policy."""
        def read():
            import math
            from .task40_predicates import read_candidate_grasps
            from .spatial_truth import robot_contacts
            robot=self.predicates.robot
            p,q=(v.detach().cpu().tolist() for v in robot.get_position_orientation(frame='world'))
            if len(p)!=3 or len(q)!=4 or not all(math.isfinite(x) for x in p+q) or abs(sum(x*x for x in q)-1)>.001:
                raise InvalidStageState('real anchor world pose unknown')
            x,y,z,w=q
            yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            t=self.real_anchor_target
            tx,ty,tz,tw=t['quaternion']
            target_yaw=math.atan2(2*(tw*tz+tx*ty),1-2*(ty*ty+tz*tz))
            Open,Inside,OnTop,ToggledOn=self.predicates.states
            microwave,bag,bar=(self.predicates.objects[k] for k in ('microwave','bag','bar'))
            def state_bool(v):
                if type(v) is bool or (type(v).__module__=='numpy' and type(v).__name__ in ('bool','bool_')):
                    return bool(v)
                raise InvalidStageState('real anchor native task truth unknown')
            truth=dict(open=state_bool(microwave.states[Open].get_value()),
                inside=state_bool(bag.states[Inside].get_value(microwave)),
                on_bar=state_bool(bag.states[OnTop].get_value(bar)),
                toggled_on=state_bool(microwave.states[ToggledOn].get_value()))
            grasps={k:read_candidate_grasps(robot,self.predicates.objects[k]) for k in ('microwave','bag')}
            states=self.predicates.grasp_state
            if any(set(v)!=set(('left','right')) or any(a not in (states.TRUE,states.FALSE) for a in v.values()) for v in grasps.values()):
                raise InvalidStageState('real anchor microwave/bag grasp evidence unknown')
            velocities=robot.get_joint_velocities().detach().cpu().tolist()
            base=robot.base_idx.detach().cpu().tolist()
            measured,_=robot.get_proprioception()
            fingers=measured.detach().cpu().reshape(-1)[49:51].tolist()
            contacts=robot_contacts(robot)
            if (len(velocities)!=28 or len(set(base))!=6 or any(type(i) is not int or not 0<=i<28 for i in base)
                    or measured.numel()!=61 or len(fingers)!=2
                    or not all(math.isfinite(x) for x in velocities+fingers)
                    or not all(-.001<=x<=.051 for x in fingers)
                    or contacts.get('available') is not True):
                raise InvalidStageState('real anchor native velocity/gripper/contact readback unknown')
            hinge=microwave_door_readback(self.predicates.objects['microwave'])
            done=self.predicates.goals[door_ref]['door_completion']
            opening=math.degrees((hinge['angle_rad']-done['start_rad'])*(1 if done['target_rad']>done['start_rad'] else -1))
            row=dict(position=p,quaternion=q,yaw_rad=yaw,distance_m=math.hypot(p[0]-t['position'][0],p[1]-t['position'][1]),
                yaw_error_rad=abs(math.remainder(target_yaw-yaw,2*math.pi)),opening_deg=opening,
                open=truth['open'],inside=truth['inside'],on_bar=truth['on_bar'],toggled_on=truth['toggled_on'],
                held_any=any(a==states.TRUE for v in grasps.values() for a in v.values()),
                grasps={k:{a:str(v) for a,v in vals.items()} for k,vals in grasps.items()},
                max_nonbase_speed=max(abs(x) for i,x in enumerate(velocities) if i not in base),
                right_fingers_m=fingers,right_command=command,contacts=contacts,
                registered_non_ground_contact=any(r['kind']!='ground' for r in contacts['pairs']),
                door_angle_rad=hinge['angle_rad'],door_start_rad=done['start_rad'],door_target_rad=done['target_rad'])
            self.record_event('real_anchor_readback',**row)
            return row
        return self._call(read)

    def capture_real_anchor(self,unit,row):
        def capture():
            import hashlib,json,re
            from benchmarks.b1k2026.simulation.official_replay import pose_inventory,scene_bindings
            from benchmarks.b1k2026.simulation.official_stage_store import FORMAT
            root=self.real_anchor_output/'anchors'/unit['unit_id']
            if root.parent.is_symlink() or not root.resolve().is_relative_to(self.real_anchor_output.resolve()):
                raise InvalidStageState('real anchor output path escapes own job')
            if not re.fullmatch(r'[A-Za-z0-9_-]+',unit['unit_id']) or root.is_symlink():
                raise InvalidStageState('real anchor output identity invalid')
            root.mkdir(parents=True,exist_ok=False)
            saved=self.store.sim.save()
            if not isinstance(saved,list) or len(saved)!=1 or not isinstance(saved[0],str):
                raise InvalidStageState('real anchor native snapshot unavailable')
            blob=saved[0].encode('utf-8');sha=hashlib.sha256(blob).hexdigest()
            scene_path=root/(sha+'.scene.json')
            with scene_path.open('xb') as f:f.write(blob)
            from benchmarks.b1k2026.simulation.semantic_trace import physical_observation
            obs=physical_observation(self.store.env,row['tick'])
            entry=dict(state_ref='native-state:'+sha,state_sha256=sha,snapshot_format=FORMAT,identity=self.store.identity,
                source=dict(start_action_index=row['tick'],origin='model_navigation'),bindings=scene_bindings(self.store.env.scene,self.store.env.task),
                pose_inventory=pose_inventory(self.store.env.scene,self.store.robot),truth=obs['truth'],
                particle_ids=sorted(int(i) for i in self.store.env.scene.active_systems['popcorn'].particle_idns))
            packet=dict(state_sha256=sha,scene_file=str(scene_path.relative_to(self.real_anchor_output)),
                metadata_file=str((root/'anchor.json').relative_to(self.real_anchor_output)),observation=row,
                target=self.real_anchor_target,particle_contact_isolation='unknown',source='actual_native_model_navigation')
            manifest=dict(packet,entry=entry)
            data=json.dumps(manifest,sort_keys=True,allow_nan=False).encode()
            with (root/'anchor.json').open('xb') as f:f.write(data)
            packet['metadata_sha256']=hashlib.sha256(data).hexdigest()
            self.record_event('real_anchor_captured',**packet)
            return packet
        return self._call(capture)

    def restore_real_anchor(self,unit,name,anchor):
        """A fresh native observable roundtrip, never pretend to restore solver or VLA memory."""
        self.real_anchor_restore_proof=None
        self.base_pose_receipt=None
        def restore():
            import hashlib,json,math
            from benchmarks.b1k2026.simulation.official_stage_store import OfficialSceneStore,state_fields
            from benchmarks.b1k2026.simulation.stage_states import compare_state
            from .stage_bundle import DIRECT_SETTINGS
            def checked_path(key,sha):
                p=self.real_anchor_output/anchor[key]
                if p.is_symlink() or not p.resolve().is_relative_to(self.real_anchor_output.resolve()) or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
                    raise InvalidStageState('real anchor immutable bytes changed')
                return p
            path=checked_path('scene_file',anchor['state_sha256'])
            m=checked_path('metadata_file',anchor['metadata_sha256'])
            packet=json.loads(m.read_text())
            if any(packet.get(k)!=v for k,v in anchor.items() if k!='metadata_sha256') or packet['entry']['state_sha256']!=anchor['state_sha256']:
                raise InvalidStageState('real anchor metadata identity changed')
            entry=packet['entry']
            self.verify_real_anchor_policy()
            self.record_event('real_anchor_branch_start',branch=name,anchor_sha256=anchor['state_sha256'])
            self.reseed_real_anchor(unit['seed'])
            self.evaluator.env.reset()
            self.control_ticks=0
            restore_ticks=[]
            self.real_anchor_restore_proof=dict(contact_ticks=restore_ticks)
            def observe_restore_tick(tick):
                from .spatial_truth import robot_contacts
                contact=robot_contacts(self.store.robot)
                restore_ticks.append(dict(tick=tick,contacts=contact))
                self.record_event('real_anchor_restore_tick',branch=name,**restore_ticks[-1])
                if contact.get('available') is not True or any(r['kind']!='ground' for r in contact.get('pairs',[])):
                    raise InvalidStageState('real anchor restore contact risk or unknown')
            native_sim=self.store.sim
            class ObservedSim:
                # No global monkeypatch or source-certified store change.
                # Observe only the four explicit public propagation calls.
                def __getattr__(self,key):return getattr(native_sim,key)
                def step_physics(self):
                    native_sim.step_physics()
                    observe_restore_tick(len(restore_ticks)+1)
            fresh=OfficialSceneStore(path.parent,ObservedSim(),self.store.env,self.store.robot,self.store.identity)
            proof=fresh.probe_restore(entry,**{k:DIRECT_SETTINGS[k] for k in
                ('propagation_steps','roundtrip_atol','stability_atol')})
            summary={key:{k:v for k,v in proof[key].items() if k!='state_fields'} for key in ('roundtrip','stability')}
            from .stage_artifacts import compact_comparison
            summary['roundtrip']['state_fields_passed']=proof['roundtrip']['state_fields']['passed']
            summary['roundtrip']['state_fields']=compact_comparison(proof['roundtrip']['state_fields'])
            summary.update(contact_ticks=restore_ticks,propagation_steps=proof['propagation_steps'],roundtrip_atol=proof['roundtrip_atol'],
                stability_atol=proof['stability_atol'])
            self.real_anchor_restore_proof=summary
            self.record_event('real_anchor_restore',branch=name,**summary)
            if not proof['roundtrip']['passed'] or not proof['stability']['passed']:
                raise InvalidStageState('real anchor observable restoration failed')
            self.predicates=fresh.refresh_predicates(self.predicates)
            observed=self.real_anchor_readback(unit['stages'][0]['goal_ref'],unit['stages'][1]['goal_ref'],None)
            before=anchor['observation']
            if (observed['held_any'] or observed['registered_non_ground_contact']
                    or any(observed[k]!=before[k] for k in ('open','inside','on_bar','toggled_on'))
                    or abs(observed['door_angle_rad']-before['door_angle_rad'])>.003):
                raise InvalidStageState('real anchor physical task/contact stability failed')
            # No relaxation of task articulation or particle metadata after the native stability probe.
            saved=self.store.sim.save()
            initial=state_fields(json.loads(path.read_text()),self.store.robot.name)
            restored=state_fields(json.loads(saved[0]),self.store.robot.name)
            from copy import deepcopy
            from benchmarks.b1k2026.simulation.official_replay import pose_inventory,pose_errors
            particle_ids=sorted(int(i) for i in self.store.env.scene.active_systems['popcorn'].particle_idns)
            if particle_ids!=entry['particle_ids'] or not particle_ids:
                raise InvalidStageState('real anchor particle identities changed on native restore')
            protected=deepcopy(restored)
            for sys in (initial['system_registry']['popcorn'],protected['system_registry']['popcorn']):
                for k in ('positions','orientations','lin_velocities','ang_velocities'):
                    del sys[k]
            if not compare_state(initial['system_registry']['popcorn'],protected['system_registry']['popcorn'],atol=0.)['passed']:
                raise InvalidStageState('real anchor particle metadata changed on native restore')
            current=dict(fields=protected,pose=pose_inventory(self.store.env.scene,self.store.robot))
            if not all(0<=v<=.003 for v in pose_errors(entry['pose_inventory'],current['pose']).values()):
                raise InvalidStageState('real anchor final observable pose differs from captured start')
            if name=='A1':
                self.real_anchor_observable_start=current
            else:
                comparison=compare_state(self.real_anchor_observable_start,current,atol=.003)
                summary['observable_pairing']=compact_comparison(comparison)
                self.record_event('real_anchor_observable_pairing',branch=name,**comparison)
                if not comparison['passed']:
                    raise InvalidStageState('real anchor observable state differs between branches')
            initial_art={k:v.get('joint_pos') for k,v in initial['objects'].items() if k!=self.store.robot.name}
            actual_art={k:v.get('joint_pos') for k,v in restored['objects'].items() if k!=self.store.robot.name}
            if not compare_state(initial_art,actual_art,atol=.003)['passed']:
                raise InvalidStageState('real anchor task articulation drift after restore')
            # Use the same v3 setter and invariant gates, including the zero-offset branch.
            yaw=observed['yaw_rad'];target=self.real_anchor_target
            q=target['quaternion'];x,y,z,w=q
            target_yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            dx=target['position'][0]-observed['position'][0];dy=target['position'][1]-observed['position'][1]
            config=dict(forward_m=0.,left_m=0.,yaw_deg=0.)
            if name.startswith('B'):
                config=dict(forward_m=math.cos(yaw)*dx+math.sin(yaw)*dy,
                    left_m=-math.sin(yaw)*dx+math.cos(yaw)*dy,yaw_deg=math.degrees(math.remainder(target_yaw-yaw,2*math.pi)))
                if math.hypot(dx,dy)>.25 or abs(config['yaw_deg'])>25.:
                    raise InvalidStageState('real anchor correction exceeds frozen SE2 bounds')
            # v3 has its own four-tick contact gate; use original store, not probe wrapper.
            receipt=apply_stage_base_pose(self.store,self.predicates,config)
            self.base_pose_receipt=receipt
            for _ in range(3):self.render()
            state=self.evaluator.instance_eval_states[0]
            state.active=True
            state.instance_id=unit['source_episode_id']
            for metric in state.metrics:metric.reset()
            obs,_=self.evaluator.env.get_obs()
            state.obs=self.evaluator._preprocess_obs(obs[0],state)
            hashes=rgb_fingerprints(state.obs)
            self._require_anchor_cameras(state.obs)
            receipt.update(render_steps=3,after_rgb_sha256=hashes)
            self.record_event('real_anchor_base_pose',branch=name,**receipt)
            return summary,receipt,config
        return self._call(restore)

    def goal_hold_steps(self, stage, default):
        return max(default, DOOR_HOLD_TICKS) if stage["stage_id"] in (DOOR_OPEN_STAGE, DOOR_CLOSE_STAGE) else default

    def goal(self, goal_ref):
        def check():
            stage_id = self.predicates.goals[goal_ref]["stage_id"]
            if stage_id not in (DOOR_OPEN_STAGE, DOOR_CLOSE_STAGE):
                return self.predicates.goal(goal_ref)
            truth = self.predicates.truth(goal_ref)
            reading = microwave_door_readback(self.predicates.objects["microwave"])
            completion = self.predicates.goals[goal_ref].get("door_completion")
            if stage_id==DOOR_OPEN_STAGE and not completion:
                raise InvalidStageState("recorded opening endpoint calibration required")
            reached = door_goal(stage_id, truth, reading["fraction"],
                                angle_rad=reading["angle_rad"], completion=completion)
            if self.base_pose is not None:
                import math
                opened_deg = math.degrees((reading['angle_rad']-completion['start_rad']) *
                    (1 if completion['target_rad'] > completion['start_rad'] else -1))
                if not math.isfinite(opened_deg) or type(truth.get('open')) is not bool:
                    raise InvalidStageState('base pose outcome angle/open unknown')
                out = self.door_pose_outcome
                sample = dict(tick=self.control_ticks, opened_angle_deg=opened_deg,
                              native_open=truth['open'], strict_instant=bool(reached))
                if out['samples'] and out['samples'][-1]['tick'] == self.control_ticks:
                    if out['samples'][-1] != sample:
                        raise InvalidStageState('base pose outcome changed without a control tick')
                else:
                    out['samples'].append(sample)
                out.update(peak_opened_angle_deg=max(s['opened_angle_deg'] for s in out['samples']),
                    final_opened_angle_deg=opened_deg, native_open_final=bool(truth['open']),
                    angle_ge_80_final=opened_deg >= 80., sample_count=len(out['samples']),
                    expected_samples=self.control_ticks+1)
                out['angle_ge_80_any'] |= opened_deg >= 80.
                out['native_open_any'] |= bool(truth['open'])
                out['strict_instant_any'] |= bool(reached)
            self.record_event("door_goal_readback", stage_id=stage_id,
                              reached=reached,
                              threshold_rad=(completion["target_rad"]-(1 if completion["target_rad"]>completion["start_rad"] else -1)*completion["tolerance_rad"]) if completion else None,
                              threshold=DOOR_CLOSED_FRACTION if stage_id == DOOR_CLOSE_STAGE else None,
                              **reading)
            return reached
        return self._call(check)

    def precondition(self, stage):
        self.active_stage=stage["stage_id"]
        if self.door_condition is not None:
            def intervention_precondition():
                if stage['stage_id']!='task040_1967bff4ce71':
                    raise InvalidStageState('door intervention is restricted to grasp')
                truth=self.predicates.truth(stage['goal_ref'])
                return (truth['open']==(self.door_condition=='open') and truth['on_bar']
                        and not truth['held'] and not truth['inside'] and not truth['toggled_on'])
            return self._call(intervention_precondition)
        return self._call(self.predicates.precondition, stage)
