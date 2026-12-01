"""N1.7 adapter for the shared workbench inference lifecycle."""
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import threading
import time
from urllib.request import urlopen

from benchmarks.b1k2026.evaluation.runner import policy_command, policy_environment


def process_ticks(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return int(text[19]) if text[0] != 'Z' else None
    except (OSError, ValueError, IndexError):
        return None


class NativeInferenceManager:
    def __init__(self, launch, bind_host='127.0.0.1'):
        self.launch = launch
        self.root = launch.root
        self.bind_host = self.host = bind_host
        self.lock = threading.RLock()
        self.record = self.root / 'outputs/shared/web_launch/native_inference_jobs.json'
        self.jobs = json.loads(self.record.read_text()) if self.record.is_file() else []
        self.processes = {}

    def _save(self):
        self.record.parent.mkdir(parents=True, exist_ok=True)
        pending = self.record.with_suffix('.pending')
        pending.write_text(json.dumps(self.jobs, ensure_ascii=False))
        pending.replace(self.record)

    def options(self):
        config = self.launch._v12_config()
        entries = []
        if config['checkpoint'].is_dir():
            entries.append(dict(path=str(config['checkpoint']), label='官方 Radio 权重',
                        model_role='official', tasks=[0], checkpoint_sha256=config['checkpoint_sha256']))
        from benchmarks.b1k2026.training_scope import checkpoint_scope
        checkpoint_indexes = list((self.root / 'training/b1k2026').glob('*/checkpoint_index.json'))
        artifact_root = self.root / 'Output/B1k2026/v0/v00'
        if artifact_root.is_dir():
            checkpoint_indexes.extend(artifact_root.glob('train*/checkpoint_index.json'))
            checkpoint_indexes.extend(artifact_root.glob('train*/step*/checkpoint/b1k2026_training.json'))
            checkpoint_indexes.extend(artifact_root.glob('train*/continuations/append*/step*/checkpoint/b1k2026_training.json'))
        for path in sorted(set(checkpoint_indexes)):
            try:
                item = json.loads(path.read_text())
                if path.name=='b1k2026_training.json':
                    plan=json.loads((path.parents[2]/'job.json').read_text())
                    if path.parent.is_symlink() or path.parent.parent.is_symlink() or item.get('run_id')!=plan.get('run_id'):
                        continue
                    item=dict(item,checkpoint=str(path.parent))
            except (OSError, ValueError, KeyError):
                continue
            if item.get('complete') is True and Path(item.get('checkpoint', '')).is_dir():
                published, job_id = False, None
                try:
                    ck = Path(item['checkpoint']).resolve()
                    manifest = json.loads((ck / 'checkpoint_manifest.json').read_text())
                    plan = json.loads((ck.parent.parent / 'job.json').read_text())
                    job_id = plan.get('workbench_job_id', plan['run_id'])
                    published = (manifest.get('checkpoint_sha256') == item['checkpoint_sha256']
                                 and manifest.get('optimizer_step') == item['optimizer_step']
                                 and manifest.get('full_training_state') is True
                                 and plan.get('run_id') == item.get('run_id'))
                except (OSError, ValueError, KeyError):
                    pass
                entries.append(dict(path=item['checkpoint'], model_role='self_trained', published=published, job_id=job_id,
                    checkpoint_sha256=item['checkpoint_sha256'], tasks=item['tasks'],
                    language_mode=item['language_mode'],
                    run_id=item.get('run_id'), optimizer_step=item['optimizer_step'],
                    training_scope=checkpoint_scope(item['checkpoint'], item),
                    label=f"{item.get('run_id', '训练权重').split('__')[-1]} / Step {item['optimizer_step']}"))
        for entry in entries:
            scope = entry.get('training_scope')
            if scope:
                entry['label'] += ' · ' + scope['label']
        return dict(benchmark='b1k2026', host=self.bind_host, gpus=self._gpus(),
            source_dir=str(config['upstream']), python_path=str(config['python']), sources=[str(config['upstream'])],
            session_isolation='connection-v1', max_envs_per_service=4,
            checkpoints=[dict(c, version='V_0_0', method=c['model_role']) for c in {e['path']:e for e in entries}.values()])

    @staticmethod
    def _gpus():
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used',
                                          '--format=csv,noheader,nounits'], text=True, timeout=10)
        gpus = []
        for line in output.strip().splitlines():
            index, name, total, used = (s.strip() for s in line.split(','))
            gpus.append(dict(index=int(index), name=name, total_mb=float(total), used_mb=float(used)))
        return gpus

    def prepare(self, request):
        allowed = {'checkpoint', 'gpu_index', 'port', 'source_dir', 'python_path', 'task', 'language_mode'}
        if not isinstance(request, dict) or set(request) - allowed:
            raise ValueError('不支持的 N1.7 推理参数')
        config = self.launch._v12_config()
        for field, key in [('source_dir', 'upstream'), ('python_path', 'python')]:
            if Path(request.get(field, '')).resolve() != config[key].resolve():
                raise ValueError('N1.7 推理须使用已验证的独立源码和环境')
        checkpoint = Path(request.get('checkpoint', '')).resolve(strict=True)
        official = checkpoint == config['checkpoint'].resolve()
        payload = dict(version='V_0_0', benchmark='b1k2026', protocol='b1k2026_websocket',
            model_role='official' if official else 'self_trained',
            task=request.get('task', 'turning_on_radio'), language_mode=request.get('language_mode', 'task_description'),
            gpu_index=request.get('gpu_index'), policy_host=self.bind_host, policy_port=request.get('port'))
        if not official:
            from benchmarks.b1k2026.contracts import inspect_inference_checkpoint
            identity = inspect_inference_checkpoint(checkpoint)
            payload.update(checkpoint=str(checkpoint), checkpoint_sha256=identity['checkpoint_sha256'], engineering_only=True)
            payload['language_mode'] = identity['language_mode']
        spec = self.launch._v12_prepare(payload, policy_only=True)
        if not official:
            from benchmarks.b1k2026.training_scope import checkpoint_scope
            spec['training_scope'] = checkpoint_scope(checkpoint, identity)
        gpus = self._gpus()
        gpu = next((g for g in gpus if g['index'] == spec['gpu_index']), None)
        if gpu is None:
            raise ValueError('所选推理 GPU 不存在')
        if gpu['total_mb'] - gpu['used_mb'] <= 8 * 1024:
            raise ValueError('推理 GPU 剩余显存须大于 8 GiB')
        with socket.socket() as probe:
            probe.bind((self.bind_host, spec['port']))
        argv = policy_command(spec)
        return dict(command=shlex.join(argv), argv=argv, serve_spec=spec, host=self.bind_host,
                    port=spec['port'], checkpoint=str(checkpoint), gpu_index=spec['gpu_index'],
                    log=str(self.record.parent / f"native-policy-{spec['port']}.log"))

    def start_for_evaluation(self, payload):
        return self.start(payload['request'], evaluation=payload['evaluation'])

    def start(self, request, *, evaluation=None):
        with self.lock:
            prepared = self.prepare(request)
            if evaluation is not None:
                spec = prepared['serve_spec']
                if spec['task_name'] != evaluation['task'] or spec['method'] != evaluation.get('model_role'):
                    raise ValueError('推理与评估任务或模型身份不匹配')
                if spec.get('language', {}).get('mode') != evaluation.get('language_mode'):
                    raise ValueError('推理与评估指令模式不匹配')
                if evaluation.get('checkpoint_sha256') and spec['checkpoint_sha256'] != evaluation['checkpoint_sha256']:
                    raise ValueError('权重身份已变化')
                if spec['method'] == 'self_trained':
                    from benchmarks.b1k2026.training_scope import enforce_scope
                    from benchmarks.b1k2026.data.audit import TASKS
                    enforce_scope(spec.get('training_scope'), evaluation.get('stage_selection'),
                                  next(i for i, name in TASKS.items() if name == spec['task_name']))
            self.record.parent.mkdir(parents=True, exist_ok=True)
            with Path(prepared['log']).open('ab') as log:
                proc = subprocess.Popen(prepared['argv'], cwd=prepared['serve_spec']['cwd'],
                    env=policy_environment(prepared['serve_spec']), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            spec = prepared['serve_spec']
            job = dict(prepared, pid=proc.pid, start_ticks=process_ticks(proc.pid), state='loading',
                       version=spec['version'], benchmark='b1k2026', method=spec['method'],
                       task_name=spec['task_name'], language=spec['language'],
                       checkpoint_sha256=spec['checkpoint_sha256'],
                       label='官方 Radio 权重' if spec['method'] == 'official' else
                             f"{spec['training_identity']['run_id']} · Step {spec['training_identity']['optimizer_step']}",
                       started_at=time.strftime('%Y-%m-%d %H:%M:%S'))
            self.processes[proc.pid] = proc
            self.jobs.append(job)
            self._save()
            return job

    def snapshot(self):
        with self.lock:
            for job in self.jobs:
                process = self.processes.get(job['pid'])
                if process is not None:
                    process.poll()
                if job['state'] in ('failed', 'stopped'):
                    continue
                ticks = process_ticks(job['pid'])
                if ticks is None or ticks != job['start_ticks']:
                    job['state'] = 'stopped' if job['state'] == 'stopping' else 'failed'
                elif job['state'] != 'stopping':
                    try:
                        with urlopen(f"http://{self.bind_host}:{job['port']}/healthz", timeout=.5) as response:
                            job['state'] = 'ready' if response.status == 200 else 'loading'
                    except OSError:
                        job['state'] = 'loading'
                if Path(job['log']).is_file():
                    with Path(job['log']).open('rb') as stream:
                        stream.seek(max(0, stream.seek(0, 2) - 12000))
                        job['log_tail'] = stream.read().decode(errors='replace')
            self._save()
            return {'jobs': list(reversed(self.jobs))}

    def resolve(self, host, port):
        if host != self.bind_host:
            return None
        matches = [j for j in self.snapshot()['jobs'] if j['port'] == port and j['state'] == 'ready']
        if len(matches) != 1:
            raise ValueError('请选择已就绪的 N1.7 推理服务')
        job = matches[0]
        spec = dict(job['serve_spec'])
        if spec.get('method') == 'self_trained':
            from benchmarks.b1k2026.training_scope import checkpoint_scope
            spec['training_scope'] = checkpoint_scope(job['checkpoint'], spec['training_identity'])
        return dict(spec, serve_spec=spec, state='ready',
                    pid=job['pid'], start_ticks=job['start_ticks'], binding='observed_process')

    def stop(self, request):
        if set(request) != {'pid', 'start_ticks', 'port', 'checkpoint'}:
            raise ValueError('请从服务列表选择要关闭的推理进程')
        with self.lock:
            matches = [j for j in self.jobs if all(j.get(k) == v for k, v in request.items())]
            ticks = process_ticks(request['pid'])
            if len(matches) != 1 or ticks is None or ticks != request['start_ticks']:
                raise ValueError('推理进程身份已变化，请刷新列表')
            for job in self.launch.snapshot():
                policies = job.get('policy_identities') or [job.get('policy_identity') or {}]
                if (job['state'] in ('running', 'starting', 'stopping', 'queued') and
                        any(policy.get('host') == self.bind_host and policy.get('port') == request['port']
                            for policy in policies)):
                    raise ValueError('该推理服务仍被评估使用，请先停止对应评估')
            os.killpg(request['pid'], signal.SIGTERM)
            matches[0]['state'] = 'stopping'
            self._save()
            return matches[0]
