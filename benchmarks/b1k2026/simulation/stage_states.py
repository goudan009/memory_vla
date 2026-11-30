"""Native post2 state capture and measured restoration inside an existing job.

No SimulationApp, job launcher or legacy serialized-state conversion. The
caller owns an initialized, single-scene 2026 environment and an output root
allocated through Workbench. Candidates stay unverified until roundtrip,
stability, initial-goal and real remainder replay checks all pass.
"""
import hashlib
import io
import math
import os
from pathlib import Path
import tempfile

from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState

IDENTITY_FIELDS = ('behavior_revision', 'omnigibson_version', 'asset_revision',
                   'scene_sha256', 'controller_sha256', 'registry_sha256')


def action_digest(actions):
    """Bind the original action values, shape and dtype to replay evidence."""
    import torch
    tensor = torch.as_tensor(actions).detach().cpu().contiguous()
    if not torch.isfinite(tensor).all():
        raise InvalidStageState('nonfinite replay actions')
    sha = hashlib.sha256(str((str(tensor.dtype), tuple(tensor.shape))).encode())
    sha.update(tensor.numpy().tobytes())
    return sha.hexdigest()


def _cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_tree(item) for item in value)
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise InvalidStageState('unsupported native state value: '+type(value).__name__)


def compare_state(expected, actual, *, atol):
    """Compare full structure, finite numerical values and discrete state exactly."""
    import torch
    if not math.isfinite(atol) or atol < 0:
        raise ValueError('explicit finite nonnegative state tolerance required')
    errors, details = [], []
    max_abs_error = 0.
    def mismatch(path, reason, a, b, absolute_error=None):
        errors.append(path+': '+reason)
        def value(v):
            if v is None or type(v) in (str, int, bool):
                return v
            if type(v) is float:
                return v if math.isfinite(v) else repr(v)
            if isinstance(v, torch.Tensor):
                return dict(type='tensor', dtype=str(v.dtype), shape=list(v.shape))
            return dict(type=type(v).__name__)
        row=dict(path=path, reason=reason, expected=value(a), actual=value(b))
        if absolute_error is not None:
            row['absolute_error']=absolute_error
        details.append(row)
    def compare(a, b, path):
        nonlocal max_abs_error
        if isinstance(a, torch.Tensor):
            if (not isinstance(b, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape
                    or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
                mismatch(path,'tensor schema/nonfinite',a,b)
            elif a.is_floating_point():
                error=float((a.cpu()-b.cpu()).abs().max()) if a.numel() else 0.
                max_abs_error=max(max_abs_error,error)
                if not torch.allclose(a.cpu(), b.cpu(), atol=atol, rtol=0):
                    mismatch(path,'numerical drift',a,b,error)
            elif not torch.equal(a.cpu(), b.cpu()):
                mismatch(path,'discrete state changed',a,b)
        elif isinstance(a, dict):
            if not isinstance(b, dict) or set(a) != set(b):
                mismatch(path,'state keys changed',a,b)
            else:
                for key in a:
                    compare(a[key], b[key], path+'/'+str(key))
        elif isinstance(a, (list, tuple)):
            if type(a) != type(b) or len(a) != len(b):
                mismatch(path,'sequence schema changed',a,b)
            else:
                for index, (x, y) in enumerate(zip(a, b)):
                    compare(x, y, path+'/'+str(index))
        elif type(a) is float and type(b) is float:
            finite=math.isfinite(a) and math.isfinite(b)
            error=abs(a-b) if finite else None
            if finite:
                max_abs_error=max(max_abs_error,error)
            if not finite or error > atol:
                mismatch(path,'scalar drift',a,b,error)
        elif type(a) != type(b) or a != b:
            mismatch(path,'value changed',a,b)
    compare(expected, actual, 'state')
    return dict(passed=not errors, differences=errors, details=details,
                max_abs_error=max_abs_error)


class NativeStateStore:
    def __init__(self, root, sim, robot, identity):
        self.root = Path(root).resolve(strict=True)
        self.sim, self.robot = sim, robot
        if (not self.root.is_dir() or len(sim.scenes) != 1
                or set(identity) != set(IDENTITY_FIELDS)
                or not all(isinstance(v, str) and v for v in identity.values())
                or identity['omnigibson_version'] != '3.9.3-post2'):
            raise InvalidStageState('bound single-scene post2 identity required')
        self.identity = dict(identity)

    def current(self):
        robot = _cpu_tree(self.robot.dump_state(serialized=False))
        if 'controller_groups' not in robot or 'ag_obj_constraint_params' not in robot:
            raise InvalidStageState('missing native controller/assisted-grasp state')
        return dict(sim=_cpu_tree(self.sim.dump_state(serialized=False)), robot=robot)

    def capture(self, request):
        import torch
        payload = dict(identity=self.identity, source=request, state=self.current())
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        data = buffer.getvalue()
        sha = hashlib.sha256(data).hexdigest()
        target = self.root/(sha+'.pt')
        fd, temporary = tempfile.mkstemp(dir=self.root, prefix='.native-stage-')
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data)
            # Content addressed, exclusive publish; never overwrite evidence.
            os.link(temporary, target)
        finally:
            os.unlink(temporary)
        return dict(state_ref='native-state:'+sha, state_sha256=sha,
                    identity=self.identity, source=request, restore_verified=False)

    def _read(self, entry):
        import torch
        sha = entry.get('state_sha256', '')
        if (len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha)
                or entry.get('state_ref') != 'native-state:'+sha
                or entry.get('identity') != self.identity):
            raise InvalidStageState('native snapshot identity mismatch')
        path = self.root/(sha+'.pt')
        if path.is_symlink():
            raise InvalidStageState('snapshot cannot be a symlink')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise InvalidStageState('native snapshot content hash mismatch')
        payload = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        if payload['identity'] != self.identity or payload['source'] != entry['source']:
            raise InvalidStageState('native snapshot source mismatch')
        return payload['state']

    def probe_restore(self, entry, *, propagation_steps, roundtrip_atol, stability_atol):
        if type(propagation_steps) is not int or propagation_steps < 1:
            raise ValueError('explicit positive physics propagation steps required')
        expected = self._read(entry)
        self.sim.load_state(expected['sim'], serialized=False)
        immediate = compare_state(expected, self.current(), atol=roundtrip_atol)
        for _ in range(propagation_steps):
            self.sim.step()
        stable = compare_state(expected, self.current(), atol=stability_atol)
        return dict(roundtrip=immediate, stability=stable,
                    propagation_steps=propagation_steps, roundtrip_atol=roundtrip_atol,
                    stability_atol=stability_atol)

    def restore(self, entry):
        proof = entry.get('verification', {})
        if (entry.get('restore_verified') is not True
                or proof.get('initial_goal_false') is not True
                or proof.get('remainder_success') is not True):
            raise InvalidStageState('snapshot lacks native restoration/replay certification')
        result = self.probe_restore(entry, propagation_steps=proof['propagation_steps'],
            roundtrip_atol=proof['roundtrip_atol'], stability_atol=proof['stability_atol'])
        if not result['roundtrip']['passed'] or not result['stability']['passed']:
            raise InvalidStageState('native snapshot roundtrip/stability failed')
        return result


def certify_replay_state(store, entry, *, actions, start, end, step, goal,
                         propagation_steps, roundtrip_atol, stability_atol,
                         precondition=None, hold_steps=1):
    """Actual action replay, without any per-frame state restoration/teleportation.

    step executes one control action in the caller's existing native env. goal
    reads the bound stage's physical predicates. The initial scene and frame
    convention must already have passed a separate compatibility check.
    """
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(actions):
        raise ValueError('invalid half-open raw action interval')
    source = entry['source']
    if (source.get('start_action_index') != start
            or source.get('end_action_index_exclusive') != end
            or source.get('source_action_length') != len(actions)
            or source.get('source_action_sha256') != action_digest(actions)):
        raise InvalidStageState('replay actions/interval differ from snapshot source')
    proof = store.probe_restore(entry, propagation_steps=propagation_steps,
        roundtrip_atol=roundtrip_atol, stability_atol=stability_atol)
    if type(hold_steps) is not int or hold_steps<1:
        raise ValueError('positive goal stability ticks required')
    proof['initial_precondition_true'] = True if precondition is None else bool(precondition())
    proof['initial_goal_false'] = not goal()
    proof['hold_steps'] = hold_steps
    proof['remainder_success'] = False
    proof['replayed_actions'] = 0
    if (proof['roundtrip']['passed'] and proof['stability']['passed'] and proof['initial_goal_false']
            and proof['initial_precondition_true']):
        stable = 0
        for index in range(start, end):
            terminated = step(actions[index])
            proof['replayed_actions'] += 1
            stable = stable + 1 if goal() else 0
            if stable >= hold_steps:
                proof['remainder_success'] = True
                break
            if terminated:
                break
    valid = (proof['roundtrip']['passed'] and proof['stability']['passed']
             and proof['initial_precondition_true'] and proof['initial_goal_false'] and proof['remainder_success'])
    return dict(entry, restore_verified=valid, verification=proof)


def replay_stage_candidates(store, requests, actions, *, initialize, step,
                            compatibility):
    """Rebuild post2 candidates from one compatible initial scene and raw actions.

    The owning Workbench worker supplies the already checked initial-scene
    loader. Never load a legacy serialized vector into post2 here. Capture is
    before action[start], with no resets or state injection between stages.
    Returned entries still require certify_replay_state for each skill.
    """
    if (compatibility.get('identity') != store.identity
            or compatibility.get('initial_scene_verified') is not True
            or compatibility.get('frame_convention') != 'state_before_action'
            or compatibility.get('controller_verified') is not True):
        raise InvalidStageState('native initial scene/controller/frame convention not certified')
    if not requests:
        raise ValueError('stage replay requests required')
    ordered = sorted(requests, key=lambda r: r['start_action_index'])
    episode = ordered[0]['source_episode_id']
    raw_identity = (ordered[0]['raw_sha256'], ordered[0]['raw_group'])
    for request in ordered:
        start, end = request['start_action_index'], request['end_action_index_exclusive']
        if (request['source_episode_id'] != episode
                or (request['raw_sha256'], request['raw_group']) != raw_identity
                or request['source_action_length'] != len(actions)
                or type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(actions)):
            raise ValueError('mixed source identity or invalid replay action range')
    initialize()
    entries, cursor = [], 0
    actions_sha256 = action_digest(actions)
    for request in ordered:
        start = request['start_action_index']
        while cursor < start:
            if step(actions[cursor]):
                raise InvalidStageState('native termination before requested stage start')
            cursor += 1
        entries.append(store.capture(dict(request, source_action_sha256=actions_sha256)))
    return entries
