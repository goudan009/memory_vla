import copy
import numpy as np
import pytest

from benchmarks.b1k2026.training.metrics import traversal_epochs
from benchmarks.b1k2026.training.validation import anchors, sample_seed, ErrorTotals


def test_action_generation_excludes_ground_truth_and_rtc_without_mutating_targets():
    from benchmarks.b1k2026.training.validation import predict_without_labels
    from unittest.mock import Mock
    inputs = dict(state=object(),action=object(),action_mask=object(),embodiment_id=object())
    original = dict(inputs)
    prediction = object()
    model = Mock()
    model.get_action.return_value = {'action_pred':prediction}
    assert predict_without_labels(model,inputs) is prediction
    model.get_action.assert_called_once_with({k:inputs[k] for k in ('state','embodiment_id')})
    assert inputs == original


def test_epochs_use_all_rank_consumed_shard_boundaries_not_sample_quotient():
    def row(step, shards, loss):
        return dict(step=step,samples=step*1000,loss=loss,rank_metrics=[
            dict(rank=r,dataset_cursor=dict(epoch=0,shard=s,offset=0)) for r,s in enumerate(shards)])
    log = 'Generated 5 shards for dataset /train\nTotal steps: 101, average shard length: 20.2'
    rows = [row(1,[1,1],3),row(2,[2,1],1),row(3,[3,2],None),row(4,[3,3],999),row(5,[3,3],2)]
    original = copy.deepcopy(rows)
    result = traversal_epochs(rows,log,2,100)
    assert result['completed'] == 1 and result['current'] == 2
    assert result['epochs'][0]['loss'] == 2
    assert result['epochs'][0]['complete'] is True
    assert result['epochs'][1]['complete'] is False
    assert result['epochs'][1]['loss'] == 2
    assert rows == original
    assert traversal_epochs(rows,'',2,100)['completed'] is None
    assert traversal_epochs([dict(step=1,samples=999999)],log,2,100)['completed'] is None
    assert traversal_epochs(rows[:2],log,2,100)['completed'] == 0
    # Rank 1 entering the next pass does not finish rank 0's last shard.
    assert traversal_epochs([row(1,[2,2],1)],log,2,100)['completed'] == 0


def test_validation_anchors_are_valid_for_whole_modality_window_and_repeatable():
    assert anchors(100, [-2,0,31]) == [2,18,35,51,68]
    assert anchors(33, [0,31]) == [0,1]
    with pytest.raises(ValueError): anchors(31,[0,31])
    assert sample_seed(42, 900, 20) == sample_seed(42, 900, 20)
    assert sample_seed(42, 900, 20) != sample_seed(42, 901, 20)


def test_group_errors_are_element_weighted_and_ignore_padded_dimensions():
    totals = ErrorTotals()
    totals.add('base', np.array([1.,3.,999.]), np.array([1.,1.,0.]))
    totals.add('base', np.array([4.]), np.array([1.]))
    result = totals.result()['base']
    assert result['mae'] == pytest.approx(8/3)
    assert result['mse'] == pytest.approx(26/3)
    assert result['count'] == 3
    with pytest.raises(ValueError): totals.add('base',np.array([np.nan]),np.ones(1))


def test_shared_worker_persists_validation_result_and_is_read_by_training_adapter(tmp_path):
    import json
    from pathlib import Path
    import sys
    import time
    from types import SimpleNamespace
    from unittest.mock import Mock
    from workbench.jobs.benchmarks import BenchmarkManager
    from benchmarks.b1k2026.training.validation_workbench import records, SOURCES
    root=Path(__file__).resolve().parents[1]
    manager=BenchmarkManager(root); manager.runs=tmp_path/'outputs/benchmarks/web'
    run='b1k2026__v0__v00__train002'
    report={'passed':True,'step':2000,'validation_loss':.2,'training_run':run}
    script=('import json,pathlib,sys,os; '
            'assert os.environ["N17_VALIDATION_CACHE_FIXTURE"] == "registered-cache"; '
            'pathlib.Path(sys.argv[1]).write_text(json.dumps('+repr(report)+'))')
    plan=dict(config=dict(kind='n17_validation',gpu=0,training_run=run,checkpoint='/checkpoint',step=2000),
        title='fixture',ready=True,required_free_mb=20000,source_files=SOURCES,
        environment={'N17_VALIDATION_CACHE_FIXTURE':'registered-cache'},
        stages=[dict(name='CPU validation fixture',argv=[sys.executable,'-c',script,'{run}/validation.json'],report='validation.json')])
    manager.prepare=Mock(return_value=plan)
    detail=manager.start({})
    deadline=time.monotonic()+10
    while detail['job']['status'] in ('starting','running') and time.monotonic()<deadline:
        time.sleep(.05);detail=manager.detail({'run':detail['job']['id']})
    assert detail['job']['status']=='complete',detail
    training=SimpleNamespace(root=root,experiment_root=tmp_path)
    actual=records(training,run)
    assert actual['results'][0]['validation_loss']==.2
    assert actual['results'][0]['job_id']==detail['job']['id']
    assert records(training,'other')['results']==[]


def test_validation_preview_uses_registered_native_environment_and_fixed_protocol(tmp_path):
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    from benchmarks.b1k2026.training.validation_workbench import prepare
    manifest=tmp_path/'data_manifest.json'
    manifest.write_text(json.dumps({'views':{'validation':{'episodes':list(range(20))}}}))
    training=SimpleNamespace(root=tmp_path,python=Path('/native/python'),upstream=Path('/upstream'),device={},
        _job=Mock(return_value=(tmp_path,dict(run_id='run',request={'data_manifest':str(manifest)}))),
        _checkpoints=Mock(return_value=[dict(path='/checkpoint',sha='hash',step=2000)]))
    with patch('subprocess.check_call') as check,patch('workbench.jobs.benchmarks.local_gpus',return_value=[dict(index=0,free_mb=30000)]):
        result=prepare(SimpleNamespace(training_adapter=training),dict(kind='n17_validation',run='run',checkpoint='/checkpoint',gpu=0))
    assert check.call_args.args[0][0]=='/native/python'
    assert result['environment']['HF_HUB_CACHE']=='/nvme3/models/.hf-cache/hub'
    assert result['ready'] is True
    assert result['config']['seed']==42 and result['config']['anchors_per_episode']==5
    with pytest.raises(ValueError,match='摘要'):
        prepare(SimpleNamespace(training_adapter=training),dict(kind='n17_validation',run='run',checkpoint='/checkpoint',gpu=0,expected_checkpoint_sha256='wrong'))


def test_fixed_heldout_registered_mcp_native_contract(tmp_path):
    import asyncio, hashlib, json
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock, patch
    from benchmarks.b1k2026.training.validation import FIXED_TRAIN_EPISODES, FIXED_VALIDATION_EPISODES, verify_fixed_identity
    from benchmarks.b1k2026.training.validation_workbench import prepare, SOURCES
    from benchmarks.b1k2026.training.workbench import V12TrainingManager
    from workbench.mcp.job_control import JobControl
    from workbench.mcp.workbench_client import WorkbenchClient, WorkbenchError
    run='b1k2026__v0__v00__train012'
    data=dict(views=dict(train=dict(tasks=[40],episodes=FIXED_TRAIN_EPISODES),
                        validation=dict(tasks=[40],episodes=FIXED_VALIDATION_EPISODES)))
    manifest=tmp_path/'data_manifest.json'; manifest.write_text(json.dumps(data))
    manifest_sha=hashlib.sha256(manifest.read_bytes()).hexdigest()
    checkpoint=tmp_path/'step020000/checkpoint'; checkpoint.mkdir(parents=True)
    (checkpoint/'processor_config.json').write_text('{}');(checkpoint/'statistics.json').write_text('{}')
    identity=dict(run_id=run,optimizer_step=20000,checkpoint_sha256='a'*64,data_manifest_sha256=manifest_sha,tasks=[40])
    source = tmp_path/'source'; source.mkdir()
    source_hashes={}
    for name in set(SOURCES)|{'benchmarks/b1k2026/training/workbench.py'}:
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True)
        raw=(Path(__file__).resolve().parents[1]/name).read_bytes();target.write_bytes(raw)
        source_hashes[name]=hashlib.sha256(raw).hexdigest()
    (source/'web_source_manifest.json').write_text(json.dumps(dict(files=source_hashes,digest='c'*64,source_commit='d'*40)))
    training=SimpleNamespace(root=source,python=Path('/native/python'),
        upstream=Path('/upstream'),device={'device_id':'a100','environment':{'TOKEN':'injected_secret_env'}},_job=Mock(return_value=(tmp_path,
            dict(run_id=run,data_manifest_sha256=manifest_sha,request={'data_manifest':str(manifest)}))),
        _checkpoints=Mock(return_value=[dict(path=str(checkpoint),sha='a'*64,step=20000)]))
    manager=SimpleNamespace(training_adapter=training)
    control=JobControl(WorkbenchClient('http://127.0.0.1:8765'))
    request=dict(mode='fixed_heldout',run_id=run,step=20000,gpu=1,notes='ledger117',
                 checkpoint_sha256='a'*64,data_manifest_sha256=manifest_sha,submission_id='heldout-test')
    free_mb=30000; calls=[]
    async def post(kind, action, config, **kwargs):
        calls.append((kind,action,dict(config),kwargs))
        assert kind=='training' and config['device']=='a100' and config['benchmark']=='b1k2026'
        native={k:v for k,v in config.items() if k not in ('device','benchmark')}
        with patch('subprocess.check_call'), patch('workbench.jobs.benchmarks.local_gpus',return_value=[dict(index=1,free_mb=free_mb)]), \
                patch('benchmarks.b1k2026.contracts.inspect_inference_checkpoint',return_value=identity):
            plan=prepare(manager,native)
        if action=='validation-preview':return plan
        assert action=='validation-start' and kwargs['submission_key']=='heldout:heldout-test'
        assert config['expected_validation_sha256']==plan['config']['validation_sha256']
        return {'job':{'id':'20261229-210000-abcd1234','kind':'n17_validation','config':plan['config']},
                'plan':dict(plan,id='20261229-210000-abcd1234'),'log':'injected_secret_log',
                'reports':[{'secret':'injected_secret_report'}]}
    control._post=post
    async def exercise():
        nonlocal free_mb
        p=await control.preview('benchmark',request)
        spec=p['native_preview']['stages'][0]['spec']
        assert spec['checkpoint']==str(checkpoint) and spec['step']==20000
        assert p['native_preview']['config']['validation_episodes']==FIXED_VALIDATION_EPISODES
        verify_fixed_identity(spec,identity,data)
        reply=await control.start('benchmark',request,p['preview_sha256'])
        assert reply['job_id']=='20261229-210000-abcd1234' and reply['training_run']==run
        assert 'injected_secret' not in json.dumps(p) and 'injected_secret' not in json.dumps(reply)
        assert 'plan' not in reply['native_receipt'] and 'log' not in reply['native_receipt']
        assert reply['native_receipt']['job']['id']==reply['job_id']
        starts=len([c for c in calls if c[1]=='validation-start'])
        with pytest.raises(WorkbenchError):
            await control.start('benchmark',dict(request,submission_id='changed'),p['preview_sha256'])
        free_mb=19999
        with pytest.raises(WorkbenchError):
            await control.start('benchmark',request,p['preview_sha256'])
        free_mb=30000
        with pytest.raises(WorkbenchError):
            await control.preview('benchmark',dict(request,checkpoint='/unregistered'))
        with pytest.raises(ValueError,match='checkpoint'):
            await control.preview('benchmark',dict(request,step=10000))
        with pytest.raises(ValueError,match='manifest'):
            await control.preview('benchmark',dict(request,data_manifest_sha256='b'*64))
        (checkpoint/'statistics.json').write_text('{"changed":true}')
        with pytest.raises(WorkbenchError):
            await control.start('benchmark',request,p['preview_sha256'])
        with pytest.raises(ValueError,match='processor'):
            verify_fixed_identity(spec,identity,data)
        assert len([c for c in calls if c[1]=='validation-start'])==starts
        bad=copy.deepcopy(data);bad['views']['validation']['episodes'][-1]=8000
        with pytest.raises(ValueError,match='split'):
            verify_fixed_identity(spec,identity,bad)
        with pytest.raises(ValueError,match='identity'):
            verify_fixed_identity(spec,dict(identity,optimizer_step=10000),data)
        with pytest.raises(ValueError,match='exact preview'):
            V12TrainingManager.validation_start(None,dict(mode='fixed_heldout'))
    asyncio.run(exercise())
