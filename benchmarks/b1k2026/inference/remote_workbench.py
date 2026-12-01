"""Native N1.7 inference over the Workbench's existing SSH transport."""
import json


class RemoteNativeInferenceManager:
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
            SOURCE=self.training.live, SETTINGS=settings, HOST=self.bind_host,
            ACTION=action, PAYLOAD=payload or {}).items()) + '\n'
        value = json.loads(self.training._ssh('python3 -', prefix + code, timeout=300))
        return value

    def options(self):
        return self._call('options')

    def snapshot(self):
        return self._call('snapshot')

    def prepare(self, request):
        return self._call('prepare', request)

    def start(self, request):
        # Sync remains the shared Workbench code deployment, never a model copy.
        if self.training.manifest()['digest'] != self.training.sync_state().get('digest'):
            raise ValueError('请先通过工作台同步 N1.7 源码，再预览并启动推理')
        return self._call('start', request)

    def start_for_evaluation(self, payload):
        if self.training.manifest()['digest'] != self.training.sync_state().get('digest'):
            raise ValueError('请先同步 N1.7 源码')
        return self._call('start_for_evaluation', payload)

    def resolve(self, host, port):
        if host != self.bind_host:
            return None
        value = self._call('resolve', {'port': int(port)})
        value['external_verifier'] = dict(ssh_host=self.host, source=self.training.live,
            project=self.training.device['b1k2026']['project'])
        return value

    def stop(self, request):
        for job in self.launch.snapshot():
            policies = job.get('policy_identities') or [job.get('policy_identity') or {}]
            if job['state'] in ('running', 'starting', 'stopping', 'queued') and any(
                    p.get('host') == self.bind_host and p.get('port') == request.get('port') for p in policies):
                raise ValueError('该推理服务仍被评估使用，请先停止对应评估')
        return self._call('stop', request)


def verify_remote_policy(serve):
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
if job['checkpoint_sha256'] != SHA:
    raise ValueError('remote checkpoint changed after preview')
if TRAINING is not None and inspect_inference_checkpoint(job['checkpoint']) != TRAINING:
    raise ValueError('remote training checkpoint identity changed')
print('verified')
'''
    prefix = '\n'.join(k + '=' + repr(v) for k, v in dict(
        SOURCE=verifier['source'], PROJECT=verifier['project'], EXTERNAL=external,
        SHA=serve['checkpoint_sha256'], TRAINING=serve.get('training_identity')).items()) + '\n'
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
        verifier['ssh_host'], 'python3 -'], input=prefix + code, text=True,
        capture_output=True, timeout=300)
    if result.returncode or result.stdout.strip() != 'verified':
        raise ValueError('远端推理身份复核失败：' + (result.stderr or result.stdout)[-2000:])
