"""Wait for selected GPU resources, then invoke the single public training CLI."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'train'), str(ROOT / 'src')]
WAITING_QUEUE_STATES = {'waiting_for_four_runs', 'waiting_for_gpus', 'queued'}


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def compute_pids(gpus):
    from dashboard_remote import compute_pids as legacy
    return legacy(gpus)


def process_start(pid):
    from dashboard_remote import process_start as legacy
    return legacy(pid)


def blockers(training, directory, config):
    selected=set(config['gpus'])
    occupied=[pid for pid in compute_pids(selected)
        if process_start(pid)!=config.get('allowed_processes',{}).get(str(pid))
        or str(pid) not in config.get('allowed_processes',{})]
    waiting=[]
    for path in (training/'queues').glob('*/status.json'):
        if path.parent==directory:
            continue
        state=read_json(path,{})
        other=read_json(path.parent/'config.json',{})
        if not selected & set(other.get('gpus',[])):
            continue
        if state.get('status') in ('training','submitted'):
            waiting.append(path.parent.name)
        elif state.get('status') in WAITING_QUEUE_STATES:
            # Submission time is stable across restarts and independent of naming.
            current=read_json(directory/'status.json',{})
            if (state.get('created_at',''),path.parent.name)<(current.get('created_at',''),directory.name):
                waiting.append(path.parent.name)
    for path in training.glob('*/config/web_launch.json'):
        if path.parents[1]==Path(config['output']):
            continue
        plan=read_json(path,{})
        if plan.get('enqueue'):
            continue
        reserved=set(plan.get('gpus',[]))
        if plan.get('validation_enabled',True) and plan.get('validation_gpu') is not None:
            reserved.add(plan['validation_gpu'])
        root=path.parents[1]
        state=read_json(root/'status.json',{})
        process=read_json(root/'config/web_process.json',{})
        if selected & reserved and state.get('status') not in ('completed','failed','cancelled') and process.get('pid') and process_start(process['pid']) is not None:
            waiting.append(root.name)
    return occupied,waiting


def run(config_path):
    if read_json(config_path).get('backend') == 'b1k2026':
        return run_native(config_path)
    directory=config_path.parent
    config=read_json(config_path)
    training=directory.parent.parent
    output=Path(config['output'])
    while not (directory/'process.json').exists():
        time.sleep(.1)
    while True:
        with (training/'.gpu_queue.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            state=read_json(directory/'status.json')
            if state['status']=='cancelled':
                return
            occupied,waiting=blockers(training,directory,config)
            if not occupied and not waiting:
                state.update(status='training',pid=os.getpid())
                atomic_json(directory/'status.json',state)
                process=read_json(output/'config/web_process.json')
                atomic_json(output/'config/web_process.json',dict(process,status='submitted'))
                atomic_json(output/config['arm']/'status.json',dict(status='submitted',step=0))
                child=subprocess.Popen(config['argv'],stdin=subprocess.DEVNULL)
                break
            state.update(status='waiting_for_gpus' if occupied else 'queued',
                unexpected_pids=occupied,waiting_for_runs=waiting,pid=os.getpid())
            atomic_json(directory/'status.json',state)
        time.sleep(5)
    code=child.wait()
    state.update(status='completed' if code==0 else 'failed',returncode=code)
    atomic_json(directory/'status.json',state)
    if code:
        atomic_json(output/'status.json',dict(status='failed',error=f'Training launcher exited {code}'))
        raise SystemExit(code)


def run_native(config_path):
    """Durable shared queue; the native adapter supplies training lifecycle.

    The lifetime lock deduplicates supervisor recovery. The device queue lock
    serializes resource checks + dispatch with legacy training. HTTP reloads
    never own or terminate these detached supervisors.
    """
    from benchmarks.b1k2026.training.workbench import V12TrainingManager, atomic
    config = read_json(config_path)
    directory = config_path.parent
    manager = V12TrainingManager(config['source'], config['device'])
    manager.queue_dispatching = True
    with (directory / 'supervisor.lock').open('a') as lifetime:
        try:
            fcntl.flock(lifetime, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while True:
            with (directory.parent.parent / '.gpu_queue.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    terminal = manager.queue_tick(config)
                except Exception as error:
                    previous = read_json(directory / 'status.json', {})
                    atomic(directory / 'status.json', dict(previous, status='failed', error=str(error)))
                    job, _ = manager._job({'run':config['run']})
                    state = read_json(job / 'status.json', {})
                    if state.get('state') in ('queued', 'waiting_for_gpus'):
                        atomic(job / 'status.json', dict(state, state='failed', error=str(error)))
                    raise
            if terminal:
                return
            time.sleep(5)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args()
    try:
        run(args.config)
    except Exception as error:
        state=read_json(args.config.parent/'status.json',{})
        atomic_json(args.config.parent/'status.json',dict(state,status='failed',error=repr(error)))
        config=read_json(args.config)
        if config.get('backend') != 'b1k2026':
            atomic_json(Path(config['output'])/'status.json',dict(status='failed',error=repr(error)))
        raise
