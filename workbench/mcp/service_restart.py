"""Fixed-scope service maintenance with a durable out-of-process receipt.

The transient user timer lives outside both target service cgroups. It repeats
the safety check while holding the exclusive shared maintenance gate. Restarting
the MCP process never implies successful completion of the restart.
"""
from __future__ import annotations

import argparse
from contextlib import asynccontextmanager, ExitStack
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

import httpx

from workbench.maintenance import maintenance_guard, MaintenanceBusy
from workbench.mcp.git_reader import get_status
from workbench.mcp.workbench_client import WorkbenchClient, WorkbenchError

ROOT = Path(__file__).resolve().parents[2]
TARGETS = {
    'workbench': ('memory-vla-web-8765.service',),
    'mcp': ('memory-vla-mcp.service',),
    'both': ('memory-vla-web-8765.service', 'memory-vla-mcp.service'),
}
PORTS = {'memory-vla-web-8765.service': 8765, 'memory-vla-mcp.service': 8767}
TERMINAL = {'complete','completed','failed','cancelled','stopped','exited',
            'interrupted','paused','deleted','review','existing'}
ID_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:-]{7,127}')


def now():
    return datetime.now(timezone.utc).isoformat()


def receipt_path(root, request_id):
    if not ID_RE.fullmatch(request_id):
        raise ValueError('invalid restart request identity')
    return Path(root) / 'outputs/memory_vla_mcp/service_restarts' / (
        hashlib.sha256(request_id.encode()).hexdigest() + '.json')


def read_receipt(root, request_id):
    path = receipt_path(root, request_id)
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if data.get('request_id') != request_id:
        raise ValueError('restart receipt identity mismatch')
    return data


def write_receipt(root, row):
    path = receipt_path(root, row['request_id'])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pending')
    with tmp.open('w', encoding='utf-8') as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(dict(row, updated_at=now()), stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def manager_cgroup_pids(name, cg):
    """Read the user manager's actual PID namespace via standard D-Bus."""
    result = subprocess.run(['busctl','--user','--json=short','call',
        'org.freedesktop.systemd1','/org/freedesktop/systemd1',
        'org.freedesktop.systemd1.Manager','GetUnitProcesses','s',name],
        capture_output=True,text=True,timeout=5,check=True)
    payload=json.loads(result.stdout)
    if (payload.get('type')!='a(sus)' or not isinstance(payload.get('data'),list)
            or len(payload['data'])!=1 or not isinstance(payload['data'][0],list)):
        raise ValueError('invalid systemd manager process inventory: '+name)
    pids=set()
    for row in payload['data'][0]:
        if (not isinstance(row,list) or len(row)!=3 or not isinstance(row[0],str)
                or not (row[0]==cg or row[0].startswith(cg+'/'))
                or type(row[1]) is not int or row[1]<=0 or row[1] in pids
                or not isinstance(row[2],str)):
            raise ValueError('invalid process in systemd manager inventory: '+name)
        pids.add(row[1])
    return pids


def stop_hooks_clear(name):
    # systemctl show may omit empty ExecStop arrays even with --all.
    # Ask the actual user manager for the typed properties.
    if name not in PORTS:
        raise ValueError('service not registered')
    encoded=''.join(c if c.isalnum() else '_'+format(ord(c),'02x') for c in name)
    for prop in ('ExecStop','ExecStopPost'):
        result=subprocess.run(['busctl','--user','--json=short','get-property',
            'org.freedesktop.systemd1','/org/freedesktop/systemd1/unit/'+encoded,
            'org.freedesktop.systemd1.Service',prop],
            capture_output=True,text=True,timeout=5,check=True)
        value=json.loads(result.stdout)
        if (value.get('type')!='a(sasbttttuii)' or value.get('data')!=[]):
            return False
    return True


def unit_state(name, *, inspect_children=True):
    if name not in PORTS:
        raise ValueError('service not registered')
    result = subprocess.run(['systemctl','--user','show','--all',name,
        '--property=LoadState,ActiveState,SubState,MainPID,ControlGroup,Result,KillMode,ExecStop,ExecStopPost,ConsistsOf,BoundBy,RequiredBy,PropagatesStopTo'],
        capture_output=True,text=True,timeout=5,check=True)
    values = dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
    pid = int(values.get('MainPID') or 0)
    if (values.get('LoadState') != 'loaded' or values.get('ActiveState') != 'active'
            or pid <= 0 or values.get('SubState') != 'running'):
        raise ValueError('service is not in a stable running state: '+name)
    children = []
    if inspect_children:
        cg = values.get('ControlGroup','')
        base = Path('/sys/fs/cgroup').resolve()
        group = (base / cg.lstrip('/')).resolve()
        if not cg.startswith('/') or not group.is_relative_to(base) or group == base:
            raise ValueError('cannot verify service cgroup: '+name)
        paths = [group/'cgroup.procs', *group.glob('**/cgroup.procs')]
        pids = set()
        for path in set(paths):
            pids.update(int(x) for x in path.read_text().split())
        if pid not in pids:
            # PID namespaces may expose host processes as PID 0. Do not
            # guess ownership: read the same systemd manager that supplied
            # MainPID, and validate every returned cgroup path and PID.
            pids = manager_cgroup_pids(name,cg)
        if pid not in pids:
            raise ValueError('service PID absent from cgroup: '+name)
        children = sorted(pids - {pid})
    return {'unit':name,'pid':pid,'control_group':values.get('ControlGroup'),
            'child_pids':children,'kill_mode':values.get('KillMode'),
            'stop_hooks_clear': (values.get('ExecStop')=='' and values.get('ExecStopPost')=='')
            or ((name==TARGETS['mcp'][0] or (name==TARGETS['workbench'][0] and values.get('KillMode')=='process')) and stop_hooks_clear(name)),
            'stop_dependents':sorted({dep for key in ('ConsistsOf','BoundBy','RequiredBy','PropagatesStopTo')
                                      for dep in values.get(key,'').split()})}


def restart_identity(unit):
    """Bind the effective stop semantics, not ephemeral status-query PIDs.

    Only the registered HTTP unit may use process-only stop semantics. Its
    installed KillMode and absence of stop hooks must be verified from systemd,
    not inferred from the repository unit file. Active native evaluations are
    verified separately from service stop semantics; other target units retain the child guard.
    """
    identity=dict(unit)
    if (unit.get('unit')==TARGETS['workbench'][0]
            and unit.get('kill_mode')=='process' and unit.get('stop_hooks_clear') is True):
        identity['child_pids']=[]
    elif unit.get('child_pids'):
        raise ValueError('target service contains child processes; refusing restart')
    if unit.get('unit')==TARGETS['mcp'][0]:
        if unit.get('stop_hooks_clear') is not True or unit.get('stop_dependents') != []:
            raise ValueError('MCP stop hooks or stop propagation are not verified clear')
    return identity


def checked_rows(value, field='jobs'):
    if not isinstance(value,dict) or value.get('error') or not isinstance(value.get(field),list):
        raise ValueError('incomplete inventory: '+field)
    if any(not isinstance(row,dict) for row in value[field]):
        raise ValueError('malformed inventory: '+field)
    return value[field]



def detached_evaluation(job, root=ROOT):
    """Prove a native runner's persisted identity and independent OS session.

    The HTTP unit uses KillMode=process. The runner is created with
    start_new_session=True and restored from its canonical job metadata.
    """
    pid=job.get('pid')
    if type(pid) is not int or pid<=1:
        raise ValueError('native evaluation PID unavailable: '+str(job.get('id')))
    root=Path(root).resolve()
    output=Path(job.get('output') or '')
    allowed=root/'Output/B1k2026/v0'
    if (not output.is_absolute() or output.resolve()!=output
            or not output.is_relative_to(allowed)
            or not re.fullmatch(r'[0-9a-f]{12}',str(job.get('id','')))):
        raise ValueError('native evaluation output identity unavailable')
    from benchmarks.b1k2026.artifact_paths import is_evaluation_directory
    from benchmarks.b1k2026.version_registry import VERSION_FOLDERS
    rel=output.relative_to(allowed)
    if not rel.parts or rel.parts[0] not in VERSION_FOLDERS or not is_evaluation_directory(Path(*rel.parts[1:]).as_posix()):
        raise ValueError('unregistered evaluation directory')
    plan=json.loads((output/'job.json').read_text())
    if (plan.get('job_id')!=job['id'] or plan.get('kind')!='b1k2026_websocket'
            or plan.get('output')!=str(output)):
        raise ValueError('evaluation job metadata mismatch')
    proc=Path('/proc')/str(pid)
    def read_stat():
        fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z' or int(fields[3])!=pid or not fields[19].isdigit():
            raise ValueError('evaluation is not a live independent session')
        return fields[19]
    from benchmarks.b1k2026.evaluation.parallel_specs import is_native_runner
    try:
        start=read_stat()
        argv=(proc/'cmdline').read_bytes().decode().strip('\0').split('\0')
        if read_stat()!=start:
            raise ValueError('evaluation runner changed during verification')
        verification='proc_session'
    except (FileNotFoundError, PermissionError):
        # MCP/Agent may run in a different PID namespace. The HTTP manager
        # owns the real Popen/DetachedEvaluation handle, so its live API
        # row + canonical job metadata + systemd manager inventory jointly
        # identify the runner. Never treat absence in our /proc as exit.
        unit=unit_state(TARGETS['workbench'][0])
        if (unit.get('kill_mode')!='process' or unit.get('stop_hooks_clear') is not True
                or pid==unit.get('pid') or pid not in manager_cgroup_pids(unit['unit'],unit['control_group'])):
            raise ValueError('evaluation host PID not independently protected')
        # The canonical plan above is durable. The live HTTP handle is
        # authoritative for PID/start/argv; its historical dashboard index
        # can lag a native pipeline submission and is not a restart gate.
        start=str(job.get('process_start') or '')
        command=job.get('runner_command')
        if job.get('state')!='running':
            raise ValueError('evaluation live handle is not running')
        if not start.isdigit() or int(start)<=0 or not isinstance(command,str) or not command:
            # Compatibility for an older server which did not expose the
            # live token/argv. Require a unique matching persisted handle.
            saved_path=root/'outputs/shared/web_launch/evaluation_jobs.json'
            if saved_path.is_symlink() or not saved_path.is_file():
                raise ValueError('evaluation live or durable identity unavailable')
            saved=json.loads(saved_path.read_text())
            matches=[r for r in saved if r.get('id')==job['id'] and r.get('pid')==pid
                     and r.get('output')==str(output) and r.get('kind')=='b1k2026_websocket']
            if len(matches)!=1:
                raise ValueError('evaluation live or durable PID identity unavailable')
            row=matches[0]
            start=str(job.get('process_start') or row.get('process_start') or '')
            if not start.isdigit() or int(start)<=0 or str(row.get('process_start'))!=start:
                raise ValueError('evaluation start token unavailable or changed')
            command=row.get('command') or ''
        argv=shlex.split(command)
        verification='workbench_live_handle_and_systemd'
    if (not is_native_runner(argv, root) or argv.count('--output')!=1
            or argv.index('--output')+1>=len(argv)
            or argv[argv.index('--output')+1]!=str(output)
            or job.get('process_start') not in (None,'',start,int(start))):
        raise ValueError('evaluation runner process identity mismatch')
    return dict(id=job['id'],kind='evaluation',device='local',pid=pid,process_start=start,
                output=str(output),verification=verification,checkpoint_sha256=job.get('checkpoint_sha256'),
                recorded_episodes=(job.get('progress') or {}).get('recorded_episodes') or 0)


def protected_jobs(inventory, *, root=ROOT, allow_detached=False):
    if inventory.get('status') != 'ok' or inventory.get('read_errors'):
        failures = [str(source.get('kind'))+'/'+str(source.get('device'))+': '+
                    str((source.get('error') or {}).get('message','unknown'))
                    for source in inventory.get('source_status',[]) if not source.get('ok')]
        raise ValueError('job inventory incomplete; no restart: '+('; '.join(failures) or 'unknown source'))
    keep = []
    for job in checked_rows(inventory,'active_jobs'):
        progress = job.get('progress') or {}
        # Remote A100 jobs run outside the local web/MCP cgroups.
        # Preserve stable worker, queue supervisor and inference identities.
        # Verified detached native evaluation workers can also be protected.
        if (job.get('kind') == 'training' and job.get('device') == 'a100'
                and job.get('state') == 'running' and progress.get('worker_alive') is True
                and type(progress.get('step')) is int and progress['step'] > 0
                and isinstance(job.get('id'),str)
                and job['id'].startswith('b1k2026__')):
            keep.append({'id':job['id'],'step':progress['step'],'device':'a100','kind':'training'})
        elif (job.get('kind')=='training' and job.get('device')=='a100'
                and job.get('state') in ('queued','waiting_for_gpus')
                and progress.get('worker_alive') is False
                and type(progress.get('step')) is int
                and isinstance(job.get('queue'),dict)
                and job['queue'].get('supervisor_alive') is True
                and isinstance(job.get('id'),str) and job['id'].startswith('b1k2026__')):
            keep.append({'id':job['id'],'step':progress['step'],'device':'a100','kind':'queue'})
        elif (job.get('kind')=='inference' and job.get('device')=='a100'
                and job.get('state') in ('ready','loading')
                and type(job.get('pid')) is int and job['pid']>0
                and str(job.get('start_ticks')).isdigit() and int(job['start_ticks'])>0
                and job.get('id')==f"{job['pid']}:{job['start_ticks']}"
                and type(job.get('port')) is int and 1<=job['port']<=65535
                and re.fullmatch(r'[0-9a-f]{64}',str(job.get('checkpoint_sha256','')))):
            keep.append({'id':job['id'],'kind':'inference','device':'a100',
                         'pid':job['pid'],'start_ticks':job['start_ticks'],
                         'port':job['port'],'checkpoint_sha256':job['checkpoint_sha256']})
        elif (allow_detached and job.get('kind')=='evaluation' and job.get('device')=='local'
                and job.get('state')=='running'):
            keep.append(detached_evaluation(job,root))
        else:
            raise ValueError('active job must be protected: '+str(job.get('id','unknown')))
    return keep


async def registered_sources(root, client):
    """Use registered managers; bootstrap the old server from its device config."""
    try:
        data = await client._request('/api/workbench/job-sources')
    except WorkbenchError as error:
        if error.status != 404:
            raise
        config = json.loads((Path(root)/'configs/workbench_devices.json').read_text())
        if (not isinstance(config,dict) or not isinstance(config.get('a100'),dict)
                or not config['a100'].get('b1k2026')
                or any(not isinstance(name,str) or not isinstance(device,dict)
                       for name,device in config.items())):
            raise ValueError('cannot verify old Workbench device registration')
        data = {'schema':'workbench-job-sources-v1','benchmarks':{
            'b1k2026':{'training':['a100'],'inference':['local','a100']},
            'b1k':{'training':sorted({'a100','local',*config}),
                   'inference':sorted({'a100',*(name for name,device in config.items()
                                                 if device.get('evaluation'))})}}}
    if not isinstance(data,dict) or data.get('schema')!='workbench-job-sources-v1':
        raise ValueError('invalid Workbench job source registration')
    sources=data.get('benchmarks')
    if not isinstance(sources,dict) or set(sources)!={'b1k2026','b1k'}:
        raise ValueError('missing registered benchmark job sources')
    for mapping in sources.values():
        if (not isinstance(mapping,dict) or set(mapping)!={'training','inference'}
                or any(not isinstance(names,list) or not names
                       or any(not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',name)
                              for name in names) or len(set(names))!=len(names)
                       for names in mapping.values())):
            raise ValueError('invalid registered job device list')
    return sources


async def inventory(client, root=ROOT, *, allow_detached=False):
    sources=await registered_sources(root,client)
    native, legacy, bench, pipe1, pipe2, auto = await asyncio.gather(
        client.get_experiments(benchmark='b1k2026',limit=100,sources=sources['b1k2026']),
        client.get_experiments(benchmark='b1k',limit=100,sources=sources['b1k']),
        client._request('/api/benchmarks/jobs'),
        client._request('/api/launch/pipeline',params={'benchmark':'b1k2026'}),
        client._request('/api/launch/pipeline',params={'benchmark':'b1k'}),
        client._request('/api/training/auto-evaluation'))
    keep = protected_jobs(native,root=root,allow_detached=allow_detached)
    if protected_jobs(legacy):
        raise ValueError('unexpected legacy training identity')
    for kind, rows in (('benchmark',checked_rows(bench)),
                       ('pipeline',checked_rows(pipe1)),('pipeline',checked_rows(pipe2))):
        for row in rows:
            # submitted pipeline receipts may be historical, but only allow
            # them if the native/legacy inventory was complete and no local
            # evaluation/inference remains active.
            state = row.get('state') or row.get('status')
            if state not in TERMINAL and not (kind == 'pipeline' and
                    state == 'submitted' and row.get('evaluation_id')):
                raise ValueError('active benchmark or pipeline: '+str(row.get('id','unknown')))
    if auto.get('available') is not True or auto.get('last_error'):
        raise ValueError('automatic evaluation inventory unavailable')
    for plan in checked_rows(auto,'plans'):
        items = plan.get('items')
        if not isinstance(items,dict):
            raise ValueError('automatic evaluation plan is malformed')
        safe_wait={'waiting_checkpoint','waiting_resources','waiting_previous_evaluation'}
        submitted={r.get('id') for r in checked_rows(pipe1) if (r.get('state') or r.get('status'))=='submitted' and r.get('evaluation_id')}
        if any(not isinstance(item,dict) or not (item.get('state') in TERMINAL
               or (item.get('state') in safe_wait and not item.get('pipeline_id'))
               or (item.get('state')=='evaluating' and item.get('pipeline_id') in submitted))
               for item in items.values()):
            raise ValueError('automatic evaluation has pending work: '+str(plan.get('id','unknown')))
    return keep


def service_source_path(path, target):
    """Only bind files which may affect the requested service at reload.

    Documentation, tests and UI assets do not prevent reloading Python service
    processes. The Workbench imports benchmark/runner/config code dynamically;
    include those paths conservatively. MCP has a smaller dependency surface.
    """
    if path.startswith(('tests/', 'docs/', 'workbench/ui/')) or path.endswith(('.md', '.rst')):
        return False
    shared = (path == 'workbench/maintenance.py' or path == 'workbench/__init__.py'
              or path.startswith('configs/') or path.startswith('workbench/systemd/')
              or path.endswith(('.service', '.timer', '.socket')))
    mcp = (path.startswith('workbench/mcp/') or shared
           or path in ('workbench/episode_validity.py',
                       'workbench/experiments/evaluation_ledger.py',
                       'workbench/artifacts/episodes.py')
           or path == 'benchmarks/b1k2026/diagnostics/offline_workbench.py'
           or path in ('benchmarks/__init__.py', 'benchmarks/b1k2026/__init__.py',
                       'benchmarks/b1k2026/diagnostics/__init__.py'))
    web = (shared or (path.startswith('workbench/') and not path.startswith('workbench/mcp/'))
           or path.startswith(('benchmarks/', 'evaluation/', 'src/', 'scripts/'))
           or '/' not in path)
    return (target in ('mcp', 'both') and mcp) or (target in ('workbench', 'both') and web)


def source_check(root, expected_commit, target):
    """Pin the actual target runtime, including stable in-progress edits.

    This is not a force restart: Git must be synchronized and conflict-free.
    A relevant dirty source is permitted only when it is a regular in-repo
    file and Python syntax is valid. Every byte is bound to the preview and
    checked again before and after restart. No Git mutations are performed.
    """
    from workbench.mcp.git_reader import _git
    if target not in TARGETS or not re.fullmatch(r'[0-9a-f]{40}', expected_commit):
        raise ValueError('registered target and full expected_commit SHA required')
    root = Path(root).resolve(strict=True)

    def assert_refs():
        state = get_status(root)
        if (state.get('head') != expected_commit or state.get('origin_main_cached') != expected_commit
                or state.get('refs_stable') is not True or state.get('operation_markers')
                or state.get('conflicts')):
            raise ValueError('source must be synchronized, stable and conflict-free')
        return state

    def capture():
        # Expand untracked directories to files instead of hashing their names.
        raw = _git(root, 'status', '--porcelain=v1', '-z', '--no-renames',
                   '--untracked-files=all')
        entries = []
        for entry in raw.decode('utf-8', 'strict').split('\0'):
            if not entry:
                continue
            status, relative = entry[:2], entry[3:]
            if status in {'DD','AU','UD','UA','DU','AA','UU'}:
                raise ValueError('unmerged source: '+relative)
            if not service_source_path(relative, target):
                continue
            p = root / relative
            if (p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root)
                    or p.resolve() != p):
                raise ValueError('target source missing, unsafe or not a regular file: '+relative)
            before = p.stat()
            if before.st_size > 8 * 1024 * 1024:
                raise ValueError('changed target source exceeds audit budget: '+relative)
            data = p.read_bytes()
            after = p.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_mode) != (
                    after.st_ino, after.st_size, after.st_mtime_ns, after.st_mode):
                raise ValueError('target source changed during verification: '+relative)
            if relative.endswith('.py'):
                try:
                    compile(data, relative, 'exec')
                except (SyntaxError, ValueError) as error:
                    raise ValueError('target Python syntax invalid: '+relative) from error
            entries.append({'path':relative,'status':status,'mode':after.st_mode,
                            'sha256':hashlib.sha256(data).hexdigest()})
            if len(entries) > 500:
                raise ValueError('target source change inventory exceeds audit budget')
        return sorted(entries,key=lambda row:row['path'])

    assert_refs()
    first = capture()
    second = capture()
    assert_refs()
    if first != second:
        raise ValueError('target source changed during verification; obtain fresh preview')
    identity = {'policy':'scoped-source-v2','expected_commit':expected_commit,
                'target':target,'dirty_runtime_files':first}
    identity['sha256'] = hashlib.sha256(json.dumps(identity,sort_keys=True,
                                      separators=(',',':')).encode()).hexdigest()
    return identity


def require_same_source(root, expected_commit, target, expected):
    if source_check(root,expected_commit,target) != expected:
        raise ValueError('target runtime source changed since preview; obtain a fresh preview')


async def preview(root, client, target, expected_commit):
    if target not in TARGETS:
        raise ValueError('target must be workbench, mcp or both')
    source_identity = source_check(root,expected_commit,target)
    # The HTTP unit deliberately uses process-only stop semantics to
    # preserve detached children. Verify installed semantics on every pass.
    # Other units must have no children. Do not bind transient query PIDs.
    for attempt in range(6):
        observed = [unit_state(name) for name in TARGETS[target]]
        try:
            units = [restart_identity(unit) for unit in observed]
            break
        except ValueError:
            if attempt==5:
                raise
            await asyncio.sleep(1)
    http_unit=next((u for u in units if u.get('unit')==TARGETS['workbench'][0]),None)
    allow_detached=(http_unit is None or (http_unit.get('kill_mode')=='process'
                                      and http_unit.get('stop_hooks_clear') is True))
    # MCP is a control-plane client, not the owner of Workbench/GPU workers.
    # A child-free unit with no stop hooks or stop propagation is independent.
    # Its mutation transactions are drained by the exclusive maintenance lock
    # in execute(). Do not require unrelated job APIs or offline GPU hosts.
    scope = 'mcp_unit_only' if target == 'mcp' else 'workbench_worker_inventory'
    keep = [] if target == 'mcp' else await inventory(client,root,allow_detached=allow_detached)
    require_same_source(root,expected_commit,target,source_identity)
    bound = {'target':target,'expected_commit':expected_commit,'units':units,'safety_scope':scope,
             'source_identity':source_identity,
             'protected_ids':sorted(job['id'] for job in keep),
             'worker_identities':sorted([{k:job[k] for k in ('id','kind','pid','process_start','start_ticks','port','output','checkpoint_sha256') if k in job} for job in keep],key=lambda j:j['id'])}
    sha = hashlib.sha256(json.dumps(bound,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(ok=True,status='preview',preview_sha256=sha,**bound,protected_jobs=keep,
                observed_service_processes=observed,
                note=('MCP-only: verified child-free unit with no stop hooks or stop propagation; '
                      'exclusive maintenance lock drains submissions. GPU job inventory is not required.'
                      if target=='mcp' else
                      'Stable target source is fingerprinted; unrelated edits are allowed. Verified independent workers are protected. Unknown workers, source changes or in-flight submissions may block restart.'))


async def schedule(root,client,request_id,target,expected_commit,preview_sha256):
    plan = await preview(root,client,target,expected_commit)
    if plan['preview_sha256'] != preview_sha256:
        raise ValueError('service or job identity changed; obtain a fresh preview')
    root = Path(root)
    path = receipt_path(root,request_id)
    path.parent.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (path.parent/'schedule.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for existing in path.parent.glob('*.json'):
            row = json.loads(existing.read_text())
            if row.get('status') in ('scheduled','running'):
                raise ValueError('another maintenance request is pending; inspect its receipt')
        if path.exists():
            raise ValueError('restart request already recorded; inspect its receipt')
        row = dict(plan,request_id=request_id,status='scheduled',ok=True,created_at=now())
        write_receipt(root,row)
        unit = 'memory-vla-safe-restart-'+path.stem[:20]
        try:
            # A transient timer survives restart of the MCP service itself.
            subprocess.run(['systemd-run','--user','--collect','--unit='+unit,
                '--on-active=8s','--property=Type=exec','--property=RuntimeMaxSec=600',
                '--working-directory='+str(root),sys.executable,'-m',
                'workbench.mcp.service_restart','--run',request_id],
                capture_output=True,text=True,timeout=10,check=True)
        except (OSError,subprocess.SubprocessError) as error:
            row.update(ok=False,status='failed',error='maintenance scheduling failed: '+type(error).__name__)
            write_receipt(root,row)
            return row
        return dict(row,maintenance_unit=unit,
                    note='Scheduled, not completed. Read engineering_action receipt after reconnect.')


async def ready(name, previous_pid):
    deadline = time.monotonic()+60
    while time.monotonic()<deadline:
        try:
            state = unit_state(name,inspect_children=False)
            if state['pid'] == previous_pid:
                raise ValueError('old service PID')
            with socket.create_connection(('127.0.0.1',PORTS[name]),timeout=2):
                pass
            if name == 'memory-vla-web-8765.service':
                data = await WorkbenchClient('http://127.0.0.1:8765')._request('/api/benchmarks/jobs')
                checked_rows(data)
            else:
                async with httpx.AsyncClient(timeout=5,trust_env=False) as client:
                    response = await client.post('http://127.0.0.1:8767/mcp',
                        headers={'Accept':'application/json, text/event-stream'},
                        json={'jsonrpc':'2.0','id':1,'method':'initialize','params':{
                        'protocolVersion':'2025-03-26','capabilities':{},
                        'clientInfo':{'name':'memory-vla-maintenance','version':'1'}}})
                    response.raise_for_status()
                    if not response.json().get('result',{}).get('protocolVersion'):
                        raise ValueError('MCP initialization response invalid')
            return state
        except (OSError,ValueError,subprocess.SubprocessError,httpx.HTTPError,RuntimeError):
            await asyncio.sleep(2)
    raise ValueError('service health verification timed out: '+name)


def verify_protected_after(before, rows, root=ROOT):
    verified=[]
    for job in before:
        current=rows.get(job['id'],{})
        kind=job.get('kind','training')
        if kind=='evaluation':
            progress=current.get('progress') or {}
            if (current.get('output')!=job['output'] or current.get('checkpoint_sha256')!=job['checkpoint_sha256']
                    or current.get('state') not in ('running','complete')
                    or (progress.get('recorded_episodes') or 0)<job['recorded_episodes']):
                raise ValueError('protected evaluation not verified: '+job['id'])
            if current['state']=='running':
                observed=detached_evaluation(current,root)
                if any(observed[k]!=job[k] for k in ('pid','process_start')):
                    raise ValueError('protected evaluation process changed: '+job['id'])
            verified.append(dict(id=job['id'],kind=kind,state=current['state'],pid=job['pid'],
                                 recorded_episodes=progress.get('recorded_episodes')))
            continue
        if kind=='inference':
            if (current.get('state') not in ('ready','loading') or current.get('device')!='a100'
                    or any(current.get(k)!=job[k] for k in
                           ('pid','start_ticks','port','checkpoint_sha256'))):
                raise ValueError('protected inference not verified: '+job['id'])
            verified.append(dict(id=job['id'],state=current['state'],kind=kind,pid=current['pid']))
            continue
        progress=current.get('progress') or {}
        state=current.get('state')
        stable=(state in ('running','complete') and progress.get('step',-1)>=job['step'])
        if kind=='queue' and state in ('queued','waiting_for_gpus'):
            stable=(progress.get('step',-1)>=job['step']
                    and (current.get('queue') or {}).get('supervisor_alive') is True)
        if not stable:
            raise ValueError('protected training/queue not verified: '+job['id'])
        verified.append(dict(id=job['id'],state=state,kind=kind,step=progress['step']))
    return verified


@asynccontextmanager
async def acquire_maintenance(root, timeout=120):
    """Wait for a short actual submission transaction, never for GPU jobs."""
    deadline=time.monotonic()+timeout
    stack=ExitStack()
    while True:
        try:
            stack.enter_context(maintenance_guard(root,exclusive=True))
            break
        except MaintenanceBusy:
            if time.monotonic()>=deadline:
                raise
            await asyncio.sleep(1)
    try:
        yield
    finally:
        stack.close()


async def execute(root,request_id):
    row = read_receipt(root,request_id)
    if not row or row.get('status') != 'scheduled':
        return
    row.update(status='running',ok=False,services_after=[])
    write_receipt(root,row)
    client = WorkbenchClient('http://127.0.0.1:8765',timeout=45)
    try:
        async with acquire_maintenance(root):
            fresh = await preview(root,client,row['target'],row['expected_commit'])
            if fresh['preview_sha256'] != row['preview_sha256']:
                raise ValueError('pre-restart service/job identity changed; no restart')
            row['protected_before'] = fresh['protected_jobs']
            for unit in fresh['units']:
                # Check the actual cgroup immediately before this restart.
                require_same_source(root,row['expected_commit'],row['target'],fresh['source_identity'])
                if restart_identity(unit_state(unit['unit'])) != unit:
                    raise ValueError('service cgroup changed before restart: '+unit['unit'])
                row['restart_attempted'] = unit['unit']
                write_receipt(root,row)
                subprocess.run(['systemctl','--user','restart',unit['unit']],
                               check=True,timeout=90,capture_output=True,text=True)
                row['services_after'].append(await ready(unit['unit'],unit['pid']))
                write_receipt(root,row)
            require_same_source(root,row['expected_commit'],row['target'],fresh['source_identity'])
            if row['target']=='mcp':
                # ready() verified the new MCP PID and protocol handshake.
                # No GPU job state is asserted by this target-scoped receipt.
                row.update(status='completed',ok=True,protected_after=[],
                           worker_verification='not_applicable_mcp_unit_only')
            else:
                after = await client.get_experiments(benchmark='b1k2026',limit=100)
                if after.get('status') != 'ok' or after.get('read_errors'):
                    raise ValueError('post-restart training inventory incomplete')
                rows = {j['id']:j for j in after.get('jobs',[])}
                row.update(status='completed',ok=True,
                           protected_after=verify_protected_after(row['protected_before'],rows,root))
    except Exception as error:
        row.update(ok=False,status='failed' if row.get('restart_attempted') else 'blocked',
                   error=str(error)[:500] if isinstance(error,(ValueError,MaintenanceBusy)) else type(error).__name__)
    write_receipt(root,row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args = parser.parse_args()
    asyncio.run(execute(ROOT,args.run))
