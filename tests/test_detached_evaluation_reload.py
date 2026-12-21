import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch, AsyncMock
import pytest
from workbench.mcp import service_restart as s

@pytest.fixture
def runner(tmp_path, request):
    script=tmp_path/'benchmarks/b1k2026/evaluation/runner.py'
    script.parent.mkdir(parents=True)
    script.write_text("import time; time.sleep(60)")
    folder=getattr(request,'param','v00')
    output=tmp_path/'Output/B1k2026/v0'/folder/'train010/step020000/eval/task040/eval001'
    output.mkdir(parents=True)
    job=dict(id='04d05c402669',kind='evaluation',device='local',state='running',
             output=str(output),checkpoint_sha256='a'*64,progress=dict(recorded_episodes=0))
    (output/'job.json').write_text(json.dumps(dict(job_id=job['id'],kind='b1k2026_websocket',output=str(output))))
    p=subprocess.Popen([sys.executable,str(script),'--output',str(output)],start_new_session=True)
    try:
        job['pid']=p.pid
        yield tmp_path,job
    finally:
        p.terminate()
        p.wait(timeout=5)

@pytest.mark.parametrize("runner", ["v00", "v04"], indirect=True)
def test_real_detached_identity(runner):
    root,job=runner
    evidence=s.detached_evaluation(job,root)
    assert evidence['pid']==job['pid']
    assert evidence['process_start'].isdigit()
    inventory=dict(status='ok',read_errors=[],active_jobs=[job])
    assert s.protected_jobs(inventory,root=root,allow_detached=True)==[evidence]
    with pytest.raises(ValueError):
        s.protected_jobs(inventory,root=root)
    assert s.verify_protected_after([evidence],{job['id']:job},root)[0]['state']=='running'
    with pytest.raises(ValueError):
        s.verify_protected_after([dict(evidence,process_start='0')],{job['id']:job},root)

def test_completed_while_reloading(runner):
    root,job=runner
    evidence=s.detached_evaluation(job,root)
    final=dict(job,state='complete',progress=dict(recorded_episodes=10))
    assert s.verify_protected_after([evidence],{job['id']:final},root)[0]['state']=='complete'

def test_mismatched_metadata_rejected(runner):
    root,job=runner
    with pytest.raises(ValueError):
        s.detached_evaluation(dict(job,id='aaaaaaaaaaaa'),root)
    with pytest.raises(ValueError):
        s.detached_evaluation(dict(job,process_start='0'),root)

def test_remote_inference_loading_does_not_block():
    job=dict(kind='inference',device='a100',state='loading',pid=123,start_ticks='456',
             id='123:456',port=5594,checkpoint_sha256='a'*64)
    keep=s.protected_jobs(dict(status='ok',read_errors=[],active_jobs=[job]))
    assert s.verify_protected_after(keep,{job['id']:job})[0]['state']=='loading'

def test_process_only_semantics_required():
    import asyncio
    unit=dict(unit=s.TARGETS['workbench'][0],pid=123,child_pids=[],kill_mode='control-group',stop_hooks_clear=True)
    inv=AsyncMock(return_value=[])
    with patch.object(s,'source_check',return_value={'sha256':'0'*64}),patch.object(s,'unit_state',return_value=unit),patch.object(s,'inventory',inv):
        asyncio.run(s.preview('/tmp',None,'workbench','a'*40))
    assert inv.call_args.kwargs['allow_detached'] is False


def test_cross_namespace_uses_durable_live_identity(runner):
    root,job=runner
    pid=job['pid']
    script=root/'benchmarks/b1k2026/evaluation/runner.py'
    saved=root/'outputs/shared/web_launch/evaluation_jobs.json'
    saved.parent.mkdir(parents=True)
    job=dict(job,pid=900000001,process_start='12345')
    row=dict(job,kind='b1k2026_websocket',
             command=f'{sys.executable} {script} --output {job["output"]}')
    saved.write_text(json.dumps([row]))
    unit=dict(unit=s.TARGETS['workbench'][0],pid=123,control_group='/test',kill_mode='process',stop_hooks_clear=True)
    with patch.object(s,'unit_state',return_value=unit),patch.object(s,'manager_cgroup_pids',return_value={123,job['pid']}):
        evidence=s.detached_evaluation(job,root)
        assert evidence['verification']=='workbench_live_handle_and_systemd'
        assert evidence['process_start']=='12345'
        with pytest.raises(ValueError):
            s.detached_evaluation(dict(job,process_start='12346'),root)
    with patch.object(s,'unit_state',return_value=unit),patch.object(s,'manager_cgroup_pids',return_value={123}):
        with pytest.raises(ValueError): s.detached_evaluation(job,root)


def test_cross_namespace_live_handle_without_historical_index(runner):
    root,job=runner
    script=root/'benchmarks/b1k2026/evaluation/runner.py'
    job=dict(job,pid=900000001,process_start='12345',
             runner_command=f'{sys.executable} {script} --output {job["output"]}')
    unit=dict(unit=s.TARGETS['workbench'][0],pid=123,control_group='/test',kill_mode='process',stop_hooks_clear=True)
    with patch.object(s,'unit_state',return_value=unit),patch.object(s,'manager_cgroup_pids',return_value={123,job['pid']}):
        assert s.detached_evaluation(job,root)['process_start']=='12345'
        with pytest.raises(ValueError):
            s.detached_evaluation(dict(job,runner_command='python unrelated.py --output '+job['output']),root)


def test_maintenance_retry_short_contention(tmp_path):
    import asyncio
    from contextlib import contextmanager
    from workbench.maintenance import MaintenanceBusy
    calls=[]
    @contextmanager
    def guard(root,exclusive=False):
        calls.append(exclusive)
        if len(calls)==1:
            raise MaintenanceBusy('short submission')
        yield
    async def run():
        async with s.acquire_maintenance(tmp_path,timeout=5):
            assert calls==[True,True]
    with patch.object(s,'maintenance_guard',guard),patch.object(s.asyncio,'sleep',new=AsyncMock()):
        asyncio.run(run())


@pytest.mark.parametrize("runner", ["v99"], indirect=True)
def test_unregistered_folder_still_fails_for_a_real_detached_runner(runner):
    root, job = runner
    with pytest.raises(ValueError, match="unregistered evaluation directory"):
        s.detached_evaluation(job, root)
