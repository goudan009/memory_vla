"""Matched control-loss pilot under the native Task40 door approach dynamics.

A measured two-hand reference is recorded once. Each preparation uses only
ordinary controller commands after restoration of the *same* audited snapshot.
The separate zero-pulse runs establish comparability before scoring recovery.
This is a single-instance diagnostic, never a task score or training dataset.
"""
import json
import math
from pathlib import Path

MODE = 'p1_recovery'
PROTOCOL = 'task040-p1-recovery-v1'
CAPTURE = '20261201-001920-c8eb0e81'
SNAPSHOT = '46d9a90c2cbc672cc03bfdb517e7ff392cf1019cd8cff43a604d3b98c424a5fa'
ROOT = Path(__file__).resolve().parents[3]
RECORD, PREPARE, LENGTH = 96, 84, 40
ON, OFF, HOLD = 8, 16, 4
DT = 1. / 30
MAX_STEPS = RECORD + 4 * (PREPARE + LENGTH)
# Pilot tolerances, fixed before simulator execution. Report raw errors too.
POS_M, ROT_RAD = 0.015, 0.08
ARMS = ('left', 'right')


def validate(request):
    keys = {'kind','mode','gpu','notes','episode','capture_job','seed'}
    if (not isinstance(request, dict) or set(request) != keys
            or request['kind'] != 'b1k2026_stage_restore' or request['mode'] != MODE
            or request['capture_job'] != CAPTURE
            or not isinstance(request['notes'], str) or not 1 <= len(request['notes'].strip()) <= 500
            or type(request['seed']) is not int or request['seed'] != 42
            or type(request['episode']) is not int or request['episode'] != 8180
            or type(request['gpu']) is not int or request['gpu'] not in (0, 1)):
        raise ValueError('fixed P1 recovery configuration required')


def capture(root, expected=None):
    from benchmarks.b1k2026.evaluation.stage_bundle import catalog_root, load_capture
    from benchmarks.b1k2026.stages.registry import StageRegistry
    registry = StageRegistry.load(catalog_root(root)/'task040.json')
    resolved = load_capture(root, registry, CAPTURE, expected_sha=expected)
    bundle = resolved['bundle']
    entry = bundle['entries']['skill_1']
    if (bundle['source_episode_id'] != 8180 or entry['state_sha256'] != SNAPSHOT
            or entry['source']['stage_id'] != 'task040_8f4e844fcf43'
            or entry['source']['start_action_index'] != 780
            or entry['truth']['held'] or entry['truth']['open']):
        raise ValueError('held-out pre-door snapshot mismatch')
    return registry.sha256, resolved


def prepare(manager, request):
    import subprocess
    from .single_arm_pilot import gpu_available
    from .restore_workbench import SOURCES
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin, B1K2026_BEHAVIOR_REVISION
    validate(request)
    gpu, uuid = gpu_available(request['gpu'], allow_shared=True)
    registry, resolved = capture(manager.root)
    native = B1K2026EvaluationMixin._v12_config()
    revision = subprocess.check_output(['git','-C',str(native['behavior_root']),'rev-parse','HEAD'],
                                       text=True,timeout=10).strip()
    if (revision != B1K2026_BEHAVIOR_REVISION or revision != resolved['bundle']['behavior_revision']
            or not native['behavior_python'].is_file()):
        raise ValueError('registered post2 simulator/scene identity changed')
    files = list(dict.fromkeys(SOURCES + [
        'benchmarks/b1k2026/simulation/p1_recovery.py',
        'benchmarks/b1k2026/simulation/single_arm_pilot.py',
        'benchmarks/b1k2026/evaluation/recovery_controller.py',
        'benchmarks/b1k2026/evaluation/stage_bundle.py',
        'benchmarks/b1k2026/evaluation/spatial_truth.py']))
    spec = dict(protocol=PROTOCOL, modes=[MODE], max_actions=MAX_STEPS, seed=42,
                requests=dict(requests=[resolved['bundle']['raw_request']]),
                behavior_root=str(native['behavior_root']), python=str(native['behavior_python']),
                behavior_revision=revision, registry_sha256=registry,
                gpu=request['gpu'], simulation_gpu_uuid=uuid,
                snapshot_sha256=SNAPSHOT, certificate=dict(job=CAPTURE,sha256=resolved['sha256']),
                source_sha256={name:digest(manager.root/name) for name in files})
    argv = ['python3','-m','benchmarks.b1k2026.simulation.restore_probe',
            '--spec','{run}/restore-spec.json','--output','{run}/restore.json']
    return dict(config=dict(request,category='engineering_test',max_actions=MAX_STEPS),
                title='Task40 · 两种构型受扰恢复物理检验', gpu=gpu, required_free_mb=16000,
                ready=gpu['free_mb']>=16000, source_files=files,
                stages=[dict(name='P1 同轨迹、两种构型、零扰动和右臂保持扰动', argv=argv,
                             spec_file='restore-spec.json', report='restore.json', spec=spec)])


def tcp(robot):
    import numpy as np
    from benchmarks.b1k2026.evaluation.spatial_truth import robot_spatial
    poses = robot_spatial(robot)['eef_poses']
    out = np.array([poses[arm]['position'] + poses[arm]['quaternion'] for arm in ARMS])
    if out.shape != (2,7) or not np.isfinite(out).all():
        raise ValueError('two measured TCP poses required')
    return out


def errors(a,b):
    import numpy as np
    p = np.linalg.norm(a[:,:3]-b[:,:3], axis=1)
    qa, qb = a[:,3:], b[:,3:]
    dot = (qa*qb).sum(1) / (np.linalg.norm(qa,axis=1)*np.linalg.norm(qb,axis=1))
    return float(max(p)), float(2*np.arccos(np.clip(abs(dot),0.,1.)).max())


def relative_error(target, actual):
    import numpy as np
    pt,rt,_ = target
    p,r,_ = actual
    w = rt @ r.transpose(0,2,1)
    rot = 0.5*np.stack((w[:,2,1]-w[:,1,2],w[:,0,2]-w[:,2,0],w[:,1,0]-w[:,0,1]),axis=1)
    return np.hstack((pt-p,rot)).ravel()


def alternative(model, reference):
    """Track an alternate local IK branch continuously with both TCPs fixed."""
    import numpy as np
    targets = [model.fk(q) for q in reference]
    J = targets[0][2][:,3:]
    _,_,vh = np.linalg.svd(J,full_matrices=True)
    n = vh[12:].T
    # Bias the local self-motion toward changing the active arm.
    direction = n @ np.linalg.svd(n[-7:],full_matrices=False)[2][0]
    lower, upper = np.asarray(model.lower), np.asarray(model.upper)
    for amplitude in (.28,-.28,.18,-.18,.12,-.12):
        offset = amplitude*direction
        result = []
        for ref, goal in zip(reference,targets):
            q = ref.copy()
            q[3:] = np.clip(q[3:]+offset, lower, upper)
            for _ in range(16):
                measured = model.fk(q)
                error = relative_error(goal,measured)
                if np.linalg.norm(error) < 5.e-4:
                    break
                j = measured[2][:,3:]
                dq = j.T @ np.linalg.solve(j@j.T+1.e-5*np.eye(12), error)
                q[3:] = np.clip(q[3:]+dq,lower,upper)
            if (np.linalg.norm(relative_error(goal,model.fk(q))) > .001
                    or np.linalg.norm(q[-7:] - ref[-7:]) < .045):
                break
            if result and np.any(abs(q[3:]-result[-1][3:]) > np.asarray(model.velocity)*DT+1.e-6):
                break
            result.append(q)
            offset = q[3:] - ref[3:]
        if len(result) == len(reference):
            return np.stack(result)
    raise ValueError('no continuous alternate two-hand IK path within joint and speed bounds')


def choose_window(poses, commands):
    import numpy as np
    choices = []
    for k in range(len(commands)-LENGTH+1):
        if np.min(commands[k:k+LENGTH,[14,22]]) < .99:
            continue
        shift = np.linalg.norm(poses[k+OFF,1,:3]-poses[k+ON,1,:3])
        choices.append((float(shift),-k))
    if not choices or max(choices)[0] < .010:
        raise ValueError('no moving open-gripper reference before door contact')
    return -max(choices)[1]


def drive(model,q,target):
    import numpy as np
    delta = target-q
    cos,sin = math.cos(q[2]), math.sin(q[2])
    d = [cos*delta[0]+sin*delta[1], -sin*delta[0]+cos*delta[1],
         math.atan2(math.sin(delta[2]), math.cos(delta[2]))]
    vel = np.clip(np.array(d)/(DT*np.asarray(model.base_cap)), -1., 1.)
    dq = DT*np.asarray(model.velocity)
    j = np.clip(q[3:]+np.clip(delta[3:],-dq,dq),model.lower,model.upper)
    return np.r_[vel,j[:11],1.,j[11:],1.]


def intervene(cmd, tick, altered, q):
    """Same eight-tick right-arm hold, after feedback, with fingers unchanged."""
    result = cmd.copy()
    if altered and ON <= tick < OFF:
        result[15:22] = q[14:21]
    return result


def summarize(rows):
    valid = [p<=POS_M and a<=ROT_RAD for p,a in rows]
    onset = next((i for i in range(OFF,len(rows)-HOLD+1)
                  if all(valid[i:i+HOLD]) and all(valid[-HOLD:])), None)
    return dict(peak_m=max(x[0] for x in rows),peak_rad=max(x[1] for x in rows),
                before_ok=all(valid[:ON]),nominal_ok=all(valid),
                initial_residual_m=rows[OFF-1][0],initial_residual_rad=rows[OFF-1][1],
                outside_at_release=not valid[OFF-1],final_m=rows[-1][0],final_rad=rows[-1][1],
                in_tolerance_at_end=all(valid[-HOLD:]),
                recovery_ticks=(onset-OFF+1 if onset is not None and not valid[OFF-1] else None))


def run(spec, output, write):
    import numpy as np
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import seed_everything
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.evaluation.recovery_controller import RecoveryController, ACT, URDF_SHA
    from .stage_scene import load_raw_scene
    from .official_stage_store import OfficialSceneStore
    from .semantic_trace import physical_observation
    from .stage_states import action_digest

    registry, resolved = capture(ROOT, spec['certificate']['sha256'])
    bundle = resolved['bundle']
    entry = bundle['entries']['skill_1']
    if (spec['protocol'] != PROTOCOL or spec['max_actions'] != MAX_STEPS or spec['seed'] != 42
            or spec['registry_sha256'] != registry or spec['snapshot_sha256'] != SNAPSHOT
            or spec['behavior_revision'] != bundle['behavior_revision']
            or spec['requests']['requests'] != [bundle['raw_request']]):
        raise ValueError('P1 control protocol changed')
    seed_everything(spec['seed'])
    env, robot, identity, all_actions, _ = load_raw_scene(
        bundle['raw_request'],spec['behavior_root'],registry,spec['behavior_revision'])
    if (abs(og.sim.get_sim_step_dt()-DT)>1.e-8 or abs(og.sim.get_physics_dt()-1/120)>1.e-8
            or {k:v.tolist() for k,v in robot.controller_action_idx.items()} != dict(
                base=[0,1,2], trunk=[3,4,5,6], arm_left=list(range(7,14)), gripper_left=[14],
                arm_right=list(range(15,22)), gripper_right=[22])):
        raise ValueError('expected native action ordering and 30/120 Hz')
    ctl = RecoveryController.from_robot(robot, enabled=True, dt=DT)
    model = ctl.model
    begin = entry['source']['start_action_index']
    template = all_actions[begin]
    actions = all_actions[begin:begin+RECORD].detach().cpu().numpy().astype(float)
    trace_path = output.parent/'p1-recovery-trace.jsonl'
    record = dict(protocol=PROTOCOL, mode=MODE, passed=False, execution_verified=False,
                  actual_physics=True, task_success_evaluated=False, generalization=False,
                  source_sha256=spec['source_sha256'], identity=identity,
                  seed=spec['seed'], snapshot_sha256=SNAPSHOT, urdf_sha256=URDF_SHA,
                  action_sha256=action_digest(all_actions), control_steps=0,
                  criteria=dict(tcp_m=POS_M,tcp_rad=ROT_RAD,hold=HOLD,
                                hold_right_arm_ticks=[ON,OFF],dt=DT),
                  phase='initialization', results={}, pair=None)
    write(output,record)

    class Direct(OfficialSceneStore):
        def snapshot_path(self, e):
            path = self.root/e['capture_filename']
            if (path.parent != self.root or path.is_symlink() or digest(path) != SNAPSHOT
                    or e['state_sha256'] != SNAPSHOT):
                raise ValueError('door start changed')
            return path

    store = Direct(resolved['root'],og.sim,env,robot,identity)

    def restore(label):
        record['phase'] = label
        write(output,record)
        seed_everything(spec['seed'])
        env.reset()
        proof = store.probe_restore(entry, **{k:bundle['settings'][k] for k in
                                    ('propagation_steps','roundtrip_atol','stability_atol')})
        if not all(proof[k]['passed'] for k in ('roundtrip','stability')):
            raise ValueError('native scene failed pose, controller or stability check')
        ctl.reset()
        return ctl.state(robot), tcp(robot)

    def verify_unheld():
        truth = physical_observation(env, begin)['truth']
        if truth['held'] or truth['grasp_unknown'] or truth['open']:
            raise ValueError('unexpected door / bag state change during pre-contact pilot')

    def step(cmd, phase, *, nominal=None, details=None):
        if (record['control_steps'] >= MAX_STEPS or cmd.shape!=(23,)
                or not np.isfinite(cmd).all() or np.any(abs(cmd[[0,1,2,14,22]])>1.00001)
                or np.any(cmd[ACT] < model.lower-1.e-4) or np.any(cmd[ACT] > model.upper+1.e-4)):
            raise ValueError('control budget or physical action bound exceeded')
        _, _, terminated, truncated, _ = env.step(template.new_tensor(cmd))
        record['control_steps'] += 1
        if bool(terminated[0] or truncated[0]):
            raise ValueError('unexpected termination before pilot endpoint')
        q, pose = ctl.state(robot), tcp(robot)
        trace.write(json.dumps(dict(run=record['phase'],phase=phase,step=record['control_steps'],
                    applied=cmd.tolist(),q=q.tolist(),tcp=pose.tolist(),corrector=details,
                    target=None if nominal is None else nominal.tolist()),allow_nan=False)+'\n')
        return q, pose

    starts = {}
    with trace_path.open('x',buffering=1) as trace:
        q0, pose0 = restore('native_reference')
        qs, poses = [q0],[pose0]
        for act in actions:
            q, pose = step(act,'expert')
            qs.append(q)
            poses.append(pose)
        verify_unheld()
        poses = np.stack(poses)
        start = choose_window(poses,actions)
        target = poses[start:start+LENGTH+1]
        base = np.stack(qs[start:start+LENGTH+1])
        if abs(base[0,2]-q0[2]) > math.pi:
            raise ValueError('preparation yaw branch mismatch')
        record['reference'] = dict(start=begin+start,end_exclusive=begin+start+LENGTH,
            pulse_motion_m=float(np.linalg.norm(target[OFF,1,:3]-target[ON,1,:3])),
            samples=LENGTH+1,source='native measured two-hand world poses')
        write(output,record)
        alt = alternative(model,base)
        for disturbed in (False,True):
            for name, path in [('primary',base),('alternate',alt)]:
                label = name+('_hold' if disturbed else '_zero')
                q, pose = restore(label)
                initial = q.copy()
                for i in range(PREPARE):
                    u = min((i+1)/(PREPARE-20),1.)
                    dest = initial + (3*u**2-2*u**3)*(path[0]-initial)
                    cmd = drive(model,q,dest)
                    cmd[:3] *= .35
                    q, pose = step(cmd,'prepare',nominal=dest)
                verify_unheld()
                starts[label] = q
                rows = [errors(pose,target[0])]
                ctl.reset()
                updates = 0
                for tick in range(LENGTH):
                    ref = path[tick+1]
                    proposal = drive(model,q,ref)
                    corrected, info = ctl.correct(proposal,q,reference=ref)
                    updates += int(info.get('applied',False))
                    cmd = intervene(corrected,tick,disturbed,q)
                    # Holding measured state after a pulse must still respect physical stops.
                    cmd[15:22] = np.clip(cmd[15:22],model.lower[-7:],model.upper[-7:])
                    q, pose = step(cmd,'track',nominal=ref,details=info)
                    rows.append(errors(pose,target[tick+1]))
                verify_unheld()
                record['results'][label] = dict(**summarize(rows[1:]),
                       start_m=rows[0][0],start_rad=rows[0][1],corrections=updates)
                write(output,record)
    res = record['results']
    separation = float(np.linalg.norm(starts['primary_zero'][14:] - starts['alternate_zero'][14:]))
    replay_error = max(float(np.max(abs(starts[n+'_zero']-starts[n+'_hold'])))
                       for n in ('primary','alternate'))
    matched = (all(r['start_m']<=POS_M and r['start_rad']<=ROT_RAD and r['before_ok']
                      for r in res.values()) and separation>=.04 and replay_error<=.01
               and res['primary_zero']['nominal_ok'] and res['alternate_zero']['nominal_ok'])
    excited = all(res[n+'_hold']['outside_at_release'] for n in ('primary','alternate'))
    record.update(phase='complete',passed=True,trace_sha256=digest(trace_path),
                  pair=dict(matched=matched, both_excited=excited, score_eligible=matched and excited,
                            right_separation_rad=separation, max_repeat_error_m_or_rad=replay_error),
                  reason='four physical tracks completed; use pair gates before interpreting recovery')
    write(output,record)
    return 0
