"""Native N1.7 inference over the Workbench's existing SSH transport."""
import json
import os
from pathlib import Path
import re


_APPEND_PATH = re.compile(
    r"(?P<prefix>(?:^|(?<=[/'\"\s{]))Output/B1k2026/v0/v00/train\d{3,})/"
    r"continuations/append\d+(?P<suffix>(?:/|(?=[\"'\s,}\]]|$)))"
)


def _canonicalize_migrated_paths(value):
    if isinstance(value, str):
        return _APPEND_PATH.sub(lambda match: match.group('prefix') + match.group('suffix'), value)
    if isinstance(value, list):
        return [_canonicalize_migrated_paths(item) for item in value]
    if isinstance(value, dict):
        return {key: _canonicalize_migrated_paths(item) for key, item in value.items()}
    return value


class RemoteNativeInferenceManager:
    auto_source_sync = True

    def __init__(self, launch, training):
        self.launch, self.training = launch, training
        self.host = training.host
        self.bind_host = self.host.split('@')[-1]

    def _call(self, action, payload=None):
        settings = self.training.device['b1k2026']
        code = '''
import json, sys, fcntl
from pathlib import Path
sys.path[:0] = [SOURCE]
from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
from benchmarks.b1k2026.inference.workbench import NativeInferenceManager
class Context(B1K2026EvaluationMixin):
    root = Path(SETTINGS['project'])
    def _v12_config(self):
        config = super()._v12_config()
        config.update(python=Path(SETTINGS['python']), upstream=Path(SETTINGS['upstream']))
        if SETTINGS.get('official_checkpoint'):
            config.update(
                checkpoint=Path(SETTINGS['official_checkpoint']),
                checkpoint_sha256=SETTINGS.get('official_checkpoint_sha256', config['checkpoint_sha256']),
            )
        return config
    def snapshot(self):
        return []
lock_path = Path(SETTINGS['project']) / 'outputs/shared/web_launch/native_inference_rpc.lock'
lock_path.parent.mkdir(parents=True, exist_ok=True)
record_lock = lock_path.open('a')
fcntl.flock(record_lock, fcntl.LOCK_EX)
manager = NativeInferenceManager(Context(), HOST)
try:
    if ACTION == 'resolve':
        value = manager.resolve(HOST, PAYLOAD['port'])
    else:
        value = getattr(manager, ACTION)(PAYLOAD) if ACTION not in ('options', 'snapshot') else getattr(manager, ACTION)()
    print(json.dumps(value))
except Exception as error:
    print(json.dumps({'error': str(error)})); sys.exit(1)
'''
        prefix = '\n'.join(k + '=' + repr(v) for k, v in dict(
            SOURCE=self.training.current_source(), SETTINGS=settings, HOST=self.bind_host,
            ACTION=action, PAYLOAD=payload or {}).items()) + '\n'
        value = json.loads(self.training._ssh('python3 -', prefix + code, timeout=300))
        return value

    def options(self):
        result = self._call('options')
        # A remote host is the source of truth, but a deployment may also
        # expose the canonical artifact tree locally (and tests use that
        # layout).  Merge additive-phase checkpoints from that tree instead
        # of dropping them when the remote response contains only its base
        # list.
        checkpoints = list(result.get('checkpoints') or [])
        seen = {row.get('path') for row in checkpoints if isinstance(row, dict)}
        root = getattr(self.training, 'root', None)
        artifact_root = root / 'Output/B1k2026/v0/v00' if root is not None else None
        if artifact_root is not None and artifact_root.is_dir():
            for attempt in ('append*', 'correction*'):
                for marker in artifact_root.glob(
                        f'train*/continuations/{attempt}/step*/checkpoint/b1k2026_training.json'):
                    try:
                        item = json.loads(marker.read_text())
                        checkpoint = str(marker.parent)
                        phase_job = marker.parents[2] / 'job.json'
                        plan = json.loads(phase_job.read_text()) if phase_job.is_file() else {}
                        if (item.get('complete') is not True or checkpoint in seen
                                or not Path(checkpoint).is_dir()
                                or item.get('run_id') != plan.get('run_id')):
                            continue
                        checkpoints.append(dict(path=checkpoint, model_role='self_trained',
                            checkpoint_sha256=item.get('checkpoint_sha256'), tasks=item.get('tasks'),
                            language_mode=item.get('language_mode'), run_id=item.get('run_id'),
                            optimizer_step=item.get('optimizer_step'),
                            label=f"{item.get('run_id', '训练权重').split('__')[-1]} / Step {item.get('optimizer_step')}"))
                        seen.add(checkpoint)
                    except (OSError, ValueError, TypeError, KeyError):
                        continue
        result['checkpoints'] = checkpoints
        return result

    def snapshot(self):
        rows = self._call('snapshot')
        # Terminal historical services may retain the pre-migration checkpoint
        # path in their immutable receipt.  Present the canonical Train path
        # to callers while leaving the remote receipt untouched.  Never
        # rewrite a live service identity in place.
        envelope = rows if isinstance(rows, dict) else {'jobs': rows}
        jobs = envelope.get('jobs')
        if not isinstance(jobs, list) or any(not isinstance(row, dict) for row in jobs):
            raise ValueError('远端推理状态接口返回格式错误，无法确认服务状态')
        return dict(envelope, jobs=[
            _canonicalize_migrated_paths(row)
            if row.get('state') in ('stopped', 'complete', 'failed', 'exited') else row
            for row in jobs])

    def prepare(self, request):
        with self.training.lock:
            self.training.ensure_source()
            return self._call('prepare', request)

    def start(self, request):
        with self.training.lock:
            self.training.ensure_source()
            return self._call('start', request)

    def start_for_evaluation(self, payload):
        with self.training.lock:
            self.training.ensure_source()
            return self._call('start_for_evaluation', payload)

    def resolve(self, host, port):
        if host != self.bind_host:
            return None
        value = self._call('resolve', {'port': int(port)})
        # The remote process record predates training-scope propagation.  Resolve
        # the exact published scope from the canonical checkpoint locally so
        # stage evaluation can enforce the authenticated binding without
        # trusting request labels or changing the running service.
        checkpoint = value.get('checkpoint')
        checkpoint = checkpoint.get('path') if isinstance(checkpoint, dict) else checkpoint
        scope = value.get('training_scope')
        if value.get('method') == 'self_trained' and checkpoint and not (isinstance(scope, dict) and scope.get('kind') in ('full', 'stage')):
            try:
                from benchmarks.b1k2026.training_scope import checkpoint_scope
                value['training_scope'] = checkpoint_scope(
                    checkpoint, value.get('training_identity') or {})
            except (OSError, ValueError, KeyError, TypeError):
                value['training_scope'] = {'kind': 'unknown', 'label': '阶段待核实'}
        # New services advertise the immutable source used by their worker.
        # Legacy services remain bound to the original live tree, which the
        # new publisher never overwrites.
        source = value.get('adapter_source') or self.training.live
        value['external_verifier'] = dict(ssh_host=self.host, source=source,
            project=self.training.device['b1k2026']['project'])
        return value

    def stop(self, request):
        for job in self.launch.snapshot():
            policies = job.get('policy_identities') or [job.get('policy_identity') or {}]
            if job['state'] in ('running', 'starting', 'stopping', 'queued') and any(
                    p.get('host') == self.bind_host and p.get('port') == request.get('port') for p in policies):
                raise ValueError('该推理服务仍被评估使用，请先停止对应评估')
        return self._call('stop', request)


def verify_remote_policy(serve, *, expected_identity=None):
    """Check remote process and published identity without streaming weights."""
    import subprocess
    verifier = serve['external_verifier']
    external = serve['external_process']
    code = '''
import json, sys
from pathlib import Path
sys.path.insert(0, SOURCE)
from benchmarks.b1k2026.inference.workbench import process_ticks
from benchmarks.b1k2026.contracts import inspect_inference_checkpoint
jobs = json.loads((Path(PROJECT) / 'outputs/shared/web_launch/native_inference_jobs.json').read_text())
matches = [j for j in jobs if j['pid'] == EXTERNAL['pid'] and j['start_ticks'] == EXTERNAL['start_ticks'] and j['port'] == EXTERNAL['port']]
if len(matches) != 1 or process_ticks(EXTERNAL['pid']) != EXTERNAL['start_ticks']:
    raise ValueError('remote policy process identity changed')
job = matches[0]
if EXPECTED is not None:
    spec = job.get('serve_spec') or {}
    observed = dict(policy={k:spec.get(k) for k in EXPECTED['policy']},
                    external={k:job.get(k) if k in ('pid','start_ticks') else spec.get(k) for k in EXPECTED['external']})
    if job.get('state') != 'ready' or observed != EXPECTED:
        raise ValueError('remote frozen ready policy fields changed')
if job['checkpoint_sha256'] != SHA:
    raise ValueError('remote checkpoint changed after preview')
if (job.get('serve_spec') or {}).get('stage_chunk_ack') is not STAGE_CHUNK:
    raise ValueError('remote policy stage chunk ACK status changed')
if {k:(job.get('serve_spec') or {}).get(k) for k in FULL_CONTROLS} != FULL_CONTROLS:
    raise ValueError('remote full Task40 controls changed after preview')
if (job.get('serve_spec') or {}).get('gripper_te_mode') != GRIPPER_MODE:
    raise ValueError('remote gripper TE mode changed after preview')
if job.get('adapter_source') and job['adapter_source'] != SOURCE:
    raise ValueError('remote policy source snapshot changed after preview')
if TRAINING is not None and inspect_inference_checkpoint(job['checkpoint']) != TRAINING:
    raise ValueError('remote training checkpoint identity changed')
print('verified')
'''
    prefix = '\n'.join(k + '=' + repr(v) for k, v in dict(
        SOURCE=verifier['source'], PROJECT=verifier['project'], EXTERNAL=external,
        SHA=serve['checkpoint_sha256'], TRAINING=serve.get('training_identity'),
        FULL_CONTROLS={k:serve.get(k) for k in ('task40_gripper_open_confirm_ticks','task40_k16_ack')},
        GRIPPER_MODE=serve.get('gripper_te_mode'), STAGE_CHUNK=serve.get('stage_chunk_ack'), EXPECTED=expected_identity).items()) + '\n'
    ssh_env = os.environ.copy()
    ssh_env.pop('LD_LIBRARY_PATH', None)
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
        verifier['ssh_host'], 'python3 -'], input=prefix + code, text=True,
        capture_output=True, timeout=300, env=ssh_env)
    if result.returncode or result.stdout.strip() != 'verified':
        raise ValueError('远端推理身份复核失败：' + (result.stderr or result.stdout)[-2000:])
