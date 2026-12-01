"""Explicit, non-resumable engineering timing mode; never a formal recipe."""
import json
import subprocess
import threading
import time


def validate_performance(request):
    enabled = request.get('performance_only', False)
    if type(enabled) is not bool:
        raise ValueError('performance_only must be boolean')
    if enabled and (request.get('engineering_only') is not True
            or request.get('preflight_only') is not True
            or len(request.get('gpus', [])) != 1
            or request.get('enqueue') or request.get('auto_resume_preflight')
            or request.get('pause_after_steps') is not None
            or request.get('stop_after_steps') != 120
            or request.get('stage_selection') is not None):
        raise ValueError('performance_only requires a direct single-GPU 120-step preflight without pause')
    return enabled


class GPUMonitor:
    def __init__(self, job, gpu):
        self.job, self.gpu = job, gpu
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.closed.set()
        self.thread.join(timeout=6)

    def _run(self):
        with (self.job / 'gpu_samples.jsonl').open('a') as stream:
            while not self.closed.is_set():
                started = time.time()
                try:
                    result = subprocess.check_output(['nvidia-smi', f'--id={self.gpu}',
                        '--query-gpu=memory.used,utilization.gpu',
                        '--format=csv,noheader,nounits'], text=True, timeout=5)
                    memory, utilization = map(float, result.strip().split(','))
                    row = dict(time=time.time(), query_started=started,
                               memory_used_mib=memory, utilization_gpu=utilization)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    row = dict(time=time.time(), error=str(error))
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                self.closed.wait(1)


def wait_for_pair(job, group, timeout=240):
    """Align post-warmup start; no parameters/optimizer or DDP are shared."""
    (job / 'performance_ready.json').write_text(json.dumps(dict(time=time.time(), group=group)))
    root = job.parents[1]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        peers = []
        for marker in root.glob('train*/preflight*/job.json'):
            plan = json.loads(marker.read_text())
            if plan['request'].get('gpu_sharing_group') == group:
                peers.append(marker.parent)
        if len(peers) > 2:
            raise RuntimeError('performance sharing group has more than two jobs')
        for peer in peers:
            status = peer / 'status.json'
            if status.is_file() and json.loads(status.read_text()).get('state') == 'failed':
                raise RuntimeError('paired performance worker failed')
        if len(peers) == 2 and all((peer / 'performance_ready.json').is_file() for peer in peers):
            return
        time.sleep(0.1)
    raise RuntimeError('paired performance warmup timed out')
