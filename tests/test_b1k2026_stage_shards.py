"""Exercise the production Workbench/MCP prepare path with CPU certificate fixtures."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pytest

from test_b1k2026_evaluation_controls import native
from test_v12_workbench_route import _training_checkpoint
from benchmarks.b1k2026.evaluation import stage_bundle, stage_shards
from benchmarks.b1k2026.evaluation.stage_artifacts import write_stage_artifact,read_stage_artifact
from benchmarks.b1k2026.evaluation.parallel_specs import materialize_parallel_specs,read_parallel_specs_file
from benchmarks.b1k2026.stages.registry import StageRegistry
from workbench.mcp.job_control import _request_config, _preview_digest

GRASP='task040_1967bff4ce71'
INDICES=[0,1,2,3,5,6,7,8,9,10]


@pytest.fixture
def request_for(native,monkeypatch):
    manager,request=native
    ck=manager.root/'Output/B1k2026/v0/v00/train001/step000004/checkpoint'
    ck.mkdir(parents=True)
    identity=_training_checkpoint(ck)
    (ck.parent.parent/'job.json').write_text(json.dumps(dict(run_id=identity['run_id'],
        data_manifest_sha256=identity['data_manifest_sha256'],request={})))
    payload=dict(schema_version=1,task_id=40,dataset_revision='fixture',annotation_revision='fixture',
        task_prompt=identity['task_prompts']['40'],stages=[dict(stage_id=s,label=s) for s in [GRASP,'other']],
        episodes=[dict(source_episode_id=8180+i,split='validation',length=20,
                occurrences=[dict(stage_id=s,occurrence_id=s,start=j*10,end=(j+1)*10)
                             for j,s in enumerate([GRASP,'other'])]) for i in range(13)])
    registry=StageRegistry(payload)
    root=manager.root/'catalog'
    root.mkdir()
    (root/'task040.json').write_text(json.dumps(payload))
    monkeypatch.setenv('B1K2026_STAGE_REGISTRY_ROOT',str(root))
    monkeypatch.setattr(manager,'_stage_gpu_preflight',lambda gpu,n:dict(gpu=gpu,environments=n))
    def certified(root,registry,*,source_episode_id):
        eid=source_episode_id
        if eid==8184:
            raise ValueError('missing physical certificate')
        digest=hashlib.sha256(str(eid).encode()).hexdigest()
        truth=dict(open=True,inside=False,held=False,on_bar=True,toggled_on=False,grasp_unknown=False)
        return dict(job_id=f'20261231-123456-{eid:08x}',sha256=digest,certified={GRASP:dict(stage_id=GRASP,
            state_ref='native-state:'+digest,goal_ref='goal:'+GRASP)},bundle=dict(source_episode_id=eid,
            entries={GRASP:dict(truth=truth)},settings=dict(hold_steps=3)))
    monkeypatch.setattr(stage_bundle,'selected_bundle',certified)
    monkeypatch.setattr(stage_bundle,'digest',lambda *a:'b'*64)
    import benchmarks.b1k2026.data.manifest as manifest
    monkeypatch.setattr(manifest,'digest',lambda *a:'a'*64)
    request.update(task='make_microwave_popcorn',gpu_index=0,policy_host='127.0.0.1',policy_port=8040,
        model_role='self_trained',engineering_only=True,checkpoint=str(ck),checkpoint_sha256=identity['checkpoint_sha256'],
        language_mode='task_description',instance=0,rollouts=10,seed=28)
    spec=manager._v12_prepare(request,policy_only=True)
    def setup(k16):
        p=dict(spec,control_mode='temporal_ensemble',rtc=False,adapter_source='fixture')
        if k16:
            p.update(execution_steps=16,control_mode='receeding_horizon',task40_k16_ack=True,task40_gripper_open_confirm_ticks=0)
        manager.policy_resolver=lambda *a:dict(p,pid=42,start_ticks='123',state='ready',serve_spec=p)
        return manager,dict(request,use_existing_policy=True,native_diagnostics=False,
            stage_selection=dict(stage_ids=[GRASP],execution='independent',language='task',registry_sha256=registry.sha256),
            **(dict(task40_k16_ack=True) if k16 else {}))
    return setup


@pytest.mark.parametrize('k16',[False,True])
@pytest.mark.parametrize('indices',[[0],INDICES])
def test_real_prepare_splits_total_without_stealing_gpu_slots(request_for,k16,indices):
    manager,req=request_for(k16)
    req.update(num_envs=2,instances=indices,environment_gpus=[0,0])
    prepared=manager.prepare(req)
    plan=prepared['plan']; stage=plan['stage_plan']
    assert _preview_digest('evaluation',_request_config('evaluation',req),prepared)
    assert plan['rollouts']==10 and len(plan['instances']['0'])==2 and plan['gpus']==[0]
    assert plan['stage_gpu_preflight']['environments']==2
    assert [len(c['plan']['units']) for c in stage['environments']]==[5,5]
    assert sorted(u['seed'] for u in stage['units'])==list(range(28,38))
    assert len({u['unit_id'] for u in stage['units']})==len({u['video_ref'] for u in stage['units']})==10
    assert stage['source_episode_ids']==[8180+i for i in indices]
    for slot,c in enumerate(stage['environments']):
        assert c['output']==f'env{slot+1:02d}'
        assert all(p['plan']['snapshot_source']=='certified_bundle' for p in c['plan']['source_parts'])
    argv=materialize_parallel_specs(prepared['argv'],plan['output'],prepared['argv'][2])
    file=Path(argv[argv.index('--parallel-specs-file')+1])
    assert read_parallel_specs_file(file,plan['output'])==plan['parallel_environments']
    if k16:
        from benchmarks.b1k2026.evaluation.stage_runner import stage_chunk_binding
        digest=plan['stage_chunk_sha256']
        assert all(c['eval_spec']['stage_chunk_sha256']==digest for c in plan['parallel_environments'])
        assert manager.prepare(dict(req,expected_stage_chunk_sha256=digest))['plan']['stage_chunk_sha256']==digest
        changed=deepcopy(plan)
        changed['stage_plan']['environments'][0]['plan']['source_parts'][0]['plan']['units'][0]['seed']+=5
        with pytest.raises(ValueError):
            stage_chunk_binding(changed)


def test_multi_source_checks_every_certificate_and_selection(request_for):
    manager,req=request_for(True)
    with pytest.raises(ValueError,match='missing physical certificate'):
        manager.prepare(dict(req,instances=[0,1,2,3,4],num_envs=2))
    for delta in (dict(num_envs=True),dict(num_envs=3),dict(instances=[0,0]),dict(instances=[0,True]),
                  dict(num_envs=2,rollouts=1),dict(num_envs=2,environment_gpus=[0,1]),
                  dict(instances=[0,1,2]),dict(instances=[0,1],capture_job_id='same')):
        with pytest.raises(ValueError):
            manager.prepare(dict(req,num_envs=2)|delta)
    for value in ((None,1), (1,1), (2,2)):
        fields={'instances':[0,1,2,3,5]} if value[0] is None else dict(instances=[0,1,2,3,5],num_envs=value[0])
        plan=manager.prepare(dict(req,**fields))['plan']
        assert len(plan['stage_plan']['environments'])==value[1]
        assert [u['source_episode_id'] for u in plan['stage_plan']['units']]==[8180+i for i in fields['instances'] for _ in range(2)]


def test_merge_by_episode_rejects_foreign_and_incomplete_acks(request_for):
    manager,req=request_for(True)
    plan=manager.prepare(dict(req,num_envs=2,instances=INDICES))['plan']
    root=Path(plan['output']);stage=plan['stage_plan']
    for i,c in enumerate(stage['environments']):
        folder=root/c['output'];folder.mkdir()
        rows=[]
        for j,u in enumerate(c['plan']['units']):
            won=j%2==0
            ack=dict(complete=True,ack_count=18,native_applied_count=18,journal_sha256='f'*64,
                **{k:u[k] for k in ('unit_id','source_episode_id','seed','attempt','state_ref')})
            rows.append(dict(u,steps=18,valid=True,sequence_success=won,stage_chunk_receipt=ack,
                stages=[dict(s,status='success' if won else 'failed') for s in u['stages']]))
        wrong=deepcopy(rows)
        wrong[1]['stage_chunk_receipt']=wrong[0]['stage_chunk_receipt']
        with pytest.raises(ValueError,match='ACK'):
            write_stage_artifact(folder,c['plan'],wrong)
        for bad in [dict(complete=False),dict(native_applied_count=17)]:
            with pytest.raises(ValueError,match='ACK'):
                write_stage_artifact(folder,c['plan'],[dict(rows[0],stage_chunk_receipt=rows[0]['stage_chunk_receipt']|bad)])
        write_stage_artifact(folder,c['plan'],rows)
    result=read_stage_artifact(root,stage,include_records=True)
    assert result['summary']['remaining_units']==0
    by_source=result['summary']['by_source_episode']
    assert len(by_source)==10 and sum(r['success'] for r in by_source)==6 and sum(r['failed'] for r in by_source)==4
    assert all(r['valid']==1 and r['pending']==0 for r in by_source)
    assert len({r['video_ref'] for r in result['records']})==10


def test_runner_consumes_worker_file_and_restarts_scene_only_on_source_change(request_for,monkeypatch):
    """Only Popen/native physics is replaced; real runner argv, journals and merges."""
    import sys
    from types import SimpleNamespace
    from benchmarks.b1k2026.evaluation import runner,stage_job
    from benchmarks.b1k2026.inference import workbench as native_service
    manager,req=request_for(False)
    prepared=manager.prepare(dict(req,num_envs=2,instances=[0,1,2,3],rollouts=8))
    plan=prepared['plan']
    root=Path(plan['output'])
    (root/'job.json').write_text(json.dumps(plan|{'job_id':'cpu-test'}))
    args=materialize_parallel_specs(prepared['argv'],root,prepared['argv'][2])
    monkeypatch.setattr(runner,'_prepare_isolated_isaac_apps',lambda *a:None)
    monkeypatch.setattr(runner,'_health',lambda *a:None)
    monkeypatch.setattr(runner,'policy_command',lambda s:[])
    monkeypatch.setattr(native_service,'process_ticks',lambda pid:'123')
    monkeypatch.setattr(runner.signal,'signal',lambda *a:None)
    running=[]; events=[]; seen=[]
    class Backend:
        def restore(self,ref): self.ticks=0
        def reset_policy(self,prompt): pass
        def precondition(self,stage):return True
        def goal(self,ref):return self.ticks>0
        def infer_chunk(self,obs,prompt):return [1]
        def observe(self):return {}
        def step(self,action):
            self.ticks+=1
            return False
    def popen(argv,**kw):
        if '--worker-slot' in argv:
            events.append(('spawn',argv[argv.index('--worker-slot')+1]))
            proc=SimpleNamespace(pid=len(events),poll=lambda:0)
            def wait():
                events.append(('wait',proc.pid))
                with monkeypatch.context() as ctx:
                    ctx.setattr(sys,'argv',argv[2:])
                    return runner.main()
            proc.wait=wait
            return proc
        assert argv[2:4]==['-m','benchmarks.b1k2026.evaluation.stage_native']
        spec=json.loads(Path(argv[argv.index('--spec')+1]).read_text())
        out=Path(argv[-1]);worker=spec['stage_plan'];i=spec['source_part']
        part=worker['source_parts'][i]
        running.append((out.name,part['instance']))
        def init(u):
            assert u['source_episode_id']==part['plan']['source_episode_id']
            path=out/u['video_ref'];path.parent.mkdir(exist_ok=True);path.write_bytes(b'cpu fixture')
            seen.append((out.name,u['seed'],u['source_episode_id']))
        result=stage_job.execute_stage_plan(out,worker,Backend(),initialize_unit=init,
                                  finalize_unit=lambda u:None,source_part=i)
        assert result['remaining_units']==0
        return SimpleNamespace(returncode=0,wait=lambda:0,poll=lambda:0)
    monkeypatch.setattr(runner.subprocess,'Popen',popen)
    monkeypatch.setattr(sys,'argv',args[2:])
    assert runner.main()==0
    assert [e[0] for e in events]==['spawn','spawn','wait','wait']
    assert running==[('env01',0),('env01',1),('env02',2),('env02',3)]
    assert [x[1] for x in seen]==list(range(req['seed'],req['seed']+8))
    report=read_stage_artifact(root,plan['stage_plan'],include_records=True)
    assert len(report['records'])==8
    assert all(row['success']==2 for row in report['summary']['by_source_episode'])
    assert all((root/r['video_ref']).is_file() for r in report['records'])
