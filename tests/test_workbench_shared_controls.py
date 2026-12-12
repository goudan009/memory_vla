"""Shared UI contracts, using temporary artifacts only (no training or services)."""
import ast
import json
import io
from pathlib import Path
import sys
import threading
import zipfile
from types import SimpleNamespace
from urllib.request import Request, urlopen

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'train'),str(ROOT/'evaluation/scripts')]
from workbench.api import server
from workbench.artifacts import episodes
from benchmarks.b1k2026.training.workbench import V12TrainingManager


def _runtime_policy_resolver(handler):
    path = ROOT / 'workbench/api/server.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    main = next(
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == 'main'
    )
    resolver = next(
        node for node in main.body
        if isinstance(node, ast.FunctionDef) and node.name == 'resolve_policy'
    )
    module = ast.fix_missing_locations(ast.Module(body=[resolver], type_ignores=[]))
    namespace = {'Handler': handler}
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace['resolve_policy']


@pytest.fixture
def manager(tmp_path):
    manager=V12TrainingManager(tmp_path)
    job=tmp_path/'Output/B1k2026/v0/v00/train001'
    job.mkdir(parents=True)
    plan=dict(run_id='b1k2026__v0__v00__train001',benchmark='b1k2026',formal_training=True,
        version='V_0_0',optimizer_steps=6000,request=dict(notes='fixture',gpus=[0,1],seed=42,finetune={'save_steps':2000}))
    (job/'job.json').write_text(json.dumps(plan))
    (job/'status.json').write_text(json.dumps(dict(state='complete',step=6000)))
    for step in (2000,4000,6000):
        path=job/f'step{step:06d}/checkpoint'
        path.mkdir(parents=True)
        identity=dict(run_id=plan['run_id'],complete=True,optimizer_step=step,tasks=[40],
                      checkpoint_sha256=f'fixture-{step}',language_mode='task_description')
        (path/'b1k2026_training.json').write_text(json.dumps(identity))
        (path/'weights.fixture').write_text('temporary checkpoint fixture')
    index=dict(identity,checkpoint=str(path))
    (job/'checkpoint_index.json').write_text(json.dumps(index))
    (job/'training_report.md').write_text('# real saved report fixture\n')
    return manager,job,plan


def test_training_detail_exposes_all_saves_report_and_lifecycle(manager):
    manager,job,plan=manager
    d=manager.detail({'run':plan['run_id']})
    assert [r['step'] for r in d['checkpoints']]==[6000,4000,2000]
    assert d['analysis_report']['text']=='# real saved report fixture\n'
    assert d['job']['can_delete'] and d['job']['delete_requires_preview']
    assert not d['job']['can_stop'] and not d['job']['resume']['available']


def test_report_archive_does_not_borrow_current_training_step(manager):
    manager,job,plan=manager
    (job/'training_report.md').write_text('Optimizer steps: 2000\n\nState: paused\n')
    detail=manager.detail({'run':plan['run_id']})
    assert detail['job']['step']==6000
    assert detail['analysis_report']['step']==2000 and detail['analysis_report']['status']=='paused'


def test_inference_catalog_and_evidence_include_all_published_checkpoints(manager,monkeypatch):
    from benchmarks.b1k2026.inference import workbench as native
    manager,job,plan=manager
    launch=SimpleNamespace(root=manager.root,_v12_config=lambda:{'checkpoint':manager.root/'absent-official',
        'upstream':manager.root,'python':Path(sys.executable)})
    monkeypatch.setattr(native.subprocess,'check_output',lambda *a,**kw:'0, fixture GPU, 80000, 0\n')
    catalog=native.NativeInferenceManager(launch).options()['checkpoints']
    assert {p['optimizer_step'] for p in catalog}=={2000,4000,6000} and len(catalog)==3
    for path in (job/'run.json',job/'data_manifest.json'):path.write_text('{}')
    _,data=manager.evidence({'run':plan['run_id']})
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names=set(archive.namelist())
    assert {'run.json','data_manifest.json','training_report.md'}<=names
    assert all(f'step{step:06d}/checkpoint/b1k2026_training.json' in names for step in (2000,4000,6000))
    assert not any('weights.fixture' in name for name in names)


def test_record_delete_is_previewed_preserves_all_outputs_and_never_changes_identity(manager):
    manager,job,plan=manager
    request=dict(run=plan['run_id'])
    original=(job/'job.json').read_bytes()
    preview=manager.delete(dict(request,preview=True))
    assert not (job/'.workbench-hidden.json').exists()
    with pytest.raises(ValueError):
        manager.delete(dict(request,confirm=True,expected_cleanup_digest='stale'))
    result=manager.delete(dict(preview,confirm=True,preview=False))
    assert result['files_preserved'] and manager.snapshot()['jobs']==[]
    assert (job/'job.json').read_bytes()==original and (job/'step006000/checkpoint').is_dir()


def test_full_output_delete_previews_nested_evaluations_once_and_keeps_audit(manager):
    manager,job,plan=manager
    evaluation=job/'step002000/eval/task040/eval001'
    evaluation.mkdir(parents=True)
    (evaluation/'job.json').write_text(json.dumps({'policy_identity':{'training_identity':{'run_id':plan['run_id']}}}))
    (evaluation/'runner.json').write_text(json.dumps({'state':'complete'}))
    sibling=job.parent/'train002'
    sibling.mkdir();(sibling/'untouched.fixture').write_text('other run')
    request=dict(run=plan['run_id'],delete_files=True)
    preview=manager.delete(dict(request,preview=True))
    assert preview['targets']==[str(job)] and evaluation.is_dir()
    with pytest.raises(ValueError):manager.delete(dict(request,confirm=True,expected_cleanup_digest='stale'))
    result=manager.delete(dict(request,**{k:v for k,v in preview.items() if k!='run'},preview=False,confirm=True))
    assert result['state']=='deleted' and not job.exists() and sibling.is_dir()
    archive=Path(result['evidence_archive'])
    assert archive.is_file() and (archive.parent/'cleanup_receipt.json').is_file()


def test_checkpoint_recycle_keeps_evaluations_and_uses_shared_restore_layout(manager):
    manager,job,plan=manager
    path=job/'step002000/checkpoint'
    evaluation=path.parent/'eval/task040/eval001'
    evaluation.mkdir(parents=True)
    request=dict(run=plan['run_id'],checkpoint=str(path))
    preview=manager.delete_checkpoint(dict(request,preview=True))
    with pytest.raises(ValueError):
        manager.delete_checkpoint(dict(request,confirm=True,expected_checkpoint='wrong'))
    result=manager.delete_checkpoint(dict(preview,confirm=True))
    assert result['status']=='trashed' and not path.exists() and evaluation.is_dir()
    trash=path.parent/'.workbench-trash'
    assert (trash/result['token']).is_dir()
    assert json.loads((trash/(result['token']+'.json')).read_text())['path']==str(path)
    assert [r['step'] for r in manager.detail({'run':plan['run_id']})['checkpoints']]==[6000,4000]


def test_active_latest_checkpoint_and_aliases_are_protected(manager,monkeypatch):
    manager,job,plan=manager
    path=job/'step006000/checkpoint'
    monkeypatch.setattr(manager,'snapshot',lambda:{'jobs':[dict(run=plan['run_id'],state='running',worker_alive=True)]})
    with pytest.raises(ValueError,match='恢复断点'):
        manager.delete_checkpoint(dict(run=plan['run_id'],checkpoint=str(path),preview=True))
    with pytest.raises(ValueError):
        manager.delete_checkpoint(dict(run=plan['run_id'],checkpoint=str(job),preview=True))


def test_scheduled_pause_saves_at_requested_step_and_keeps_original_budget(manager,monkeypatch):
    from benchmarks.b1k2026.training.worker import pause_requested
    manager,job,plan=manager
    plan['stop_control']='optimizer-step-v1'
    (job/'job.json').write_text(json.dumps(plan))
    monkeypatch.setattr(manager,'snapshot',lambda:{'jobs':[dict(run=plan['run_id'],state='running',step=2100,worker_alive=True)]})
    request=dict(run=plan['run_id'])
    result=manager.stop(dict(request,next_checkpoint=True))
    assert result['stop_after_step']==4000
    assert not pause_requested(job,3999) and pause_requested(job,4000)
    assert manager.stop(dict(request,step=2250))['stop_after_step']==2250
    with pytest.raises(ValueError):manager.stop(dict(request,step=2100))
    assert json.loads((job/'job.json').read_text())['optimizer_steps']==6000


def test_frozen_legacy_worker_keeps_its_true_optimizer_boundary(manager,monkeypatch):
    manager,job,plan=manager
    monkeypatch.setattr(manager,'snapshot',lambda:{'jobs':[dict(run=plan['run_id'],state='running',step=2100,worker_alive=True)]})
    with pytest.raises(ValueError,match='历史冻结'):
        manager.stop(dict(run=plan['run_id'],step=4000))
    assert not (job/'pause.request').exists()
    assert manager.stop(dict(run=plan['run_id'],next_checkpoint=True))['stop_after_step']==2101


@pytest.mark.parametrize('delete_run',[False,True])
def test_shared_delete_checks_remote_native_services_and_all_policy_identities(delete_run):
    path='/fixture/train001/step002000/checkpoint'
    calls=[]
    manager=SimpleNamespace(host='user@a100',detail=lambda request:{'job':{'output':'/fixture/train001'}},
        delete=lambda request:calls.append(request),delete_checkpoint=lambda request:calls.append(request))
    service_job={'state':'ready','serve_spec':{'checkpoint':{'path':path}},'port':8041}
    remote=SimpleNamespace(bind_host='a100',snapshot=lambda:{'jobs':[service_job]})
    handler=server.Handler.__new__(server.Handler)
    handler.inference_devices={};handler.inference_manager=None;handler.native_inference_manager=None
    handler.native_inference_devices={'a100':remote};handler.evaluation_devices={}
    evaluations=[]
    handler.launch_manager=SimpleNamespace(snapshot=lambda:evaluations)
    request=dict(checkpoint=path,preview=True)
    with pytest.raises(ValueError,match='推理服务'):
        handler._delete_training_checkpoint(manager,request,delete_run=delete_run)
    assert not calls
    service_job['state']='stopped'
    evaluations.append(dict(id='active',state='running',policy_identities=[{'host':'other','checkpoint':'/other'},
        {'host':'a100','checkpoint':{'path':path}}]))
    with pytest.raises(ValueError,match='评估任务'):
        handler._delete_training_checkpoint(manager,request,delete_run=delete_run)
    evaluations[0]['state']='complete'
    handler._delete_training_checkpoint(manager,request,delete_run=delete_run)
    assert calls==[request]


def test_shared_delete_checks_an_active_act_policy_service():
    path='/fixture/act/checkpoints/000100/pretrained_model'
    calls=[]
    manager=SimpleNamespace(host='127.0.0.1',detail=lambda request:{'job':{'output':'/fixture/act'}},
        delete=lambda request:calls.append(request),delete_checkpoint=lambda request:calls.append(request))
    act_job={'state':'ready','checkpoint':path,'serve_spec':{'checkpoint':{'path':path}},'port':5591}
    act=SimpleNamespace(bind_host='127.0.0.1',snapshot=lambda:{'jobs':[act_job]})
    handler=server.Handler.__new__(server.Handler)
    handler.inference_devices={};handler.inference_manager=None;handler.native_inference_manager=None
    handler.native_inference_devices={};handler.act_inference=act;handler.evaluation_devices={}
    handler.launch_manager=SimpleNamespace(snapshot=lambda:[])
    request=dict(checkpoint=path,preview=True)
    with pytest.raises(ValueError,match='推理服务'):
        handler._delete_training_checkpoint(manager,request)
    assert not calls
    act_job['state']='stopped'
    handler._delete_training_checkpoint(manager,request)
    assert calls==[request]


def test_optional_act_failure_does_not_hide_groot_inventory(tmp_path):
    class BrokenACT:
        @staticmethod
        def options():
            raise ModuleNotFoundError("No module named 'benchmarks'")

        @staticmethod
        def snapshot():
            raise ModuleNotFoundError("No module named 'benchmarks'")

    gr00t_training=SimpleNamespace(
        options=lambda:{
            'label':'A100 GR00T',
            'model_versions':{'V_0_0':{'benchmark':'b1k2026'}},
            'checkpoints':[],
        },
        snapshot=lambda:{'jobs':[{'id':'gr00t-train','state':'running'}]},
    )
    gr00t_inference=SimpleNamespace(
        options=lambda:{
            'checkpoints':[],
            'model_versions':{'V_0_0':{'benchmark':'b1k2026'}},
        },
        snapshot=lambda:{'jobs':[{'id':'gr00t-infer','state':'ready'}]},
    )

    class Handler(server.Handler):
        root=tmp_path
        training_manager=SimpleNamespace()
        training_devices={'a100':gr00t_training}
        b1k2026_training=gr00t_training
        act_training=BrokenACT()
        inference_manager=SimpleNamespace()
        native_inference_devices={'a100':gr00t_inference}
        act_inference=BrokenACT()
        evaluation_devices={}

    http=server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=http.serve_forever,daemon=True)
    thread.start()
    base=f'http://127.0.0.1:{http.server_port}'
    try:
        with urlopen(base+'/api/training/options?device=a100&benchmark=b1k2026') as response:
            training=json.load(response)
        with urlopen(base+'/api/training/jobs?device=a100&benchmark=b1k2026') as response:
            training_jobs=json.load(response)
        with urlopen(base+'/api/inference/options?device=a100&benchmark=b1k2026') as response:
            inference=json.load(response)
        with urlopen(base+'/api/inference/jobs?device=a100&benchmark=b1k2026') as response:
            inference_jobs=json.load(response)
    finally:
        http.shutdown();http.server_close();thread.join(3)

    assert training['label']=='A100 GR00T'
    assert training['optional_backends']['ACT']['state']=='unavailable'
    assert training['optional_backends']['ACT']['error_type']=='ModuleNotFoundError'
    assert training_jobs['jobs']==[{'id':'gr00t-train','state':'running'}]
    assert training_jobs['optional_backends']['ACT']['state']=='unavailable'
    assert inference['model_versions']['V_0_0']['benchmark']=='b1k2026'
    assert inference['optional_backends']['ACT']['state']=='unavailable'
    assert inference_jobs['jobs']==[{'id':'gr00t-infer','state':'ready'}]
    assert inference_jobs['optional_backends']['ACT']['state']=='unavailable'


def test_policy_resolver_prefers_native_gr00t_before_optional_act():
    calls = []

    class Native:
        bind_host = '172.28.62.17'

        @staticmethod
        def resolve(host, port):
            calls.append(('native', host, port))
            return {'method': 'official', 'port': port}

    class BrokenACT:
        bind_host = '172.28.62.17'

        @staticmethod
        def resolve(host, port):
            calls.append(('act', host, port))
            raise ModuleNotFoundError("No module named 'benchmarks.b1k2026.act'")

    class Handler:
        act_inference = BrokenACT()
        native_inference_devices = {'a100': Native()}
        native_inference_manager = SimpleNamespace(bind_host='127.0.0.1')
        inference_devices = {}

    value = _runtime_policy_resolver(Handler)('172.28.62.17', 5580)

    assert value['method'] == 'official'
    assert calls == [('native', '172.28.62.17', 5580)]


def test_act_resolver_error_is_not_swallowed_after_native_miss():
    calls = []

    class Native:
        bind_host = '172.28.62.17'

        @staticmethod
        def resolve(host, port):
            calls.append('native')
            return None

    class BrokenACT:
        bind_host = '172.28.62.17'

        @staticmethod
        def resolve(host, port):
            calls.append('act')
            raise ValueError('ACT source snapshot unavailable')

    class Handler:
        act_inference = BrokenACT()
        native_inference_devices = {'a100': Native()}
        native_inference_manager = SimpleNamespace(bind_host='127.0.0.1')
        inference_devices = {}

    with pytest.raises(ValueError, match='ACT source snapshot unavailable'):
        _runtime_policy_resolver(Handler)('172.28.62.17', 5591)

    assert calls == ['native', 'act']


def test_native_gr00t_identity_error_still_fails_closed_before_act():
    calls = []

    class Native:
        bind_host = '127.0.0.1'

        @staticmethod
        def resolve(host, port):
            calls.append('native')
            raise ValueError('N1.7 policy identity changed')

    class ACT:
        bind_host = '127.0.0.1'

        @staticmethod
        def resolve(host, port):
            calls.append('act')
            return {'method': 'act'}

    class Handler:
        act_inference = ACT()
        native_inference_devices = {'local': Native()}
        native_inference_manager = Native()
        inference_devices = {}

    with pytest.raises(ValueError, match='N1.7 policy identity changed'):
        _runtime_policy_resolver(Handler)('127.0.0.1', 5580)

    assert calls == ['native']


def test_native_live_progress_reuses_preview_publisher_without_extra_policy_steps(tmp_path,monkeypatch):
    from benchmarks.b1k2026.evaluation.evaluator import configure_recording
    import groot_live_preview
    monkeypatch.setattr(groot_live_preview,'INTERVAL_SECONDS',0)
    # This fake evaluator only publishes GPU metadata; it does not use CUDA.
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    class Scalar:
        def item(self):return 40
    class Evaluator:
        robot_camera_names={}
        def __init__(self):
            self.instance_eval_states=[SimpleNamespace(obs={'task_id':Scalar()},instance_id=301)]
            self.steps=0
        def _step_fn(self,active):
            self.steps+=1
            return [False],[False]
        def _write_video(self,state):
            raise AssertionError('Preview must not render or write video')
        def run(self,instances,**kwargs):
            for _ in range(5):self._step_fn([0])
    output=tmp_path/'env00'
    configure_recording(Evaluator,steps_per_frame=24,seed=42,seed_stride=2,seed_everything=lambda seed:None,output=output)
    evaluator=Evaluator();evaluator.run([301],rollout_id=1)
    state=groot_live_preview.read_preview(tmp_path)['environments'][0]
    assert evaluator.steps==5 and state['action_steps']==5 and state['seed']==44
    assert state['cameras']==[] and state['status']=='closed'


def test_shared_http_notes_review_and_preview_resolve_native_episode_without_video(tmp_path):
    out=tmp_path/'Output/B1k2026/v0/v00/train001/step006000/eval/task040/eval001'
    out.mkdir(parents=True)
    job=dict(id='native',kind='b1k2026_websocket',output=str(out),task_id='make_microwave_popcorn',
        native_episode_keys=['env01/json/first.json'],native_metrics=[{'instance_id':301,'success':False}])
    launch=SimpleNamespace(root=tmp_path,snapshot=lambda:[job])
    class Handler(server.Handler):
        root=tmp_path
        launch_manager=launch
        benchmark_manager=None
    http=server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{http.server_port}'
    target=dict(run='b1k2026/native',episode_index=1,episode_key='native:env01/json/first.json')
    def post(route,value):
        with urlopen(Request(base+route,data=json.dumps(value).encode(),headers={'Content-Type':'application/json'})) as response:
            return json.load(response)
    try:
        assert post('/api/episode-notes',dict(target,notes='观察到未开门'))['notes']=='观察到未开门'
        stage=server.human_review.stage_options(40)[0]
        cause=stage['causes'][0]
        review=dict(reached_stage=stage['id'],root_cause=cause['id'],specific_reason=cause['notes'][0]['id'])
        saved=post('/api/human-review',dict(target,review=review))
        assert saved['source']=='human' and saved['key']==target['episode_key']
        with urlopen(base+'/api/human-review?run=b1k2026/native') as response:
            data=json.load(response)['episodes'][target['episode_key']]
        assert data['reviewed'] and data['notes']['notes']=='观察到未开门'
        # Add an earlier-sorting artifact: the saved review still belongs to its stable key.
        job['native_episode_keys'].insert(0,'env00/json/new.json')
        job['native_metrics'].insert(0,{'instance_id':302})
        directory,rows=episodes.resolve('b1k2026/native',tmp_path,launch,None)
        assert episodes.target(rows,1,target['episode_key'])['episode_index']==2
        assert server.human_review.read(directory,episodes.target(rows,2))['key']==target['episode_key']
        assert post('/api/human-review',dict(target,action='delete'))['deleted']
    finally:
        http.shutdown();http.server_close();thread.join(3)


def test_stage_unit_notes_use_terminal_unit_identity_and_video(tmp_path):
    out=tmp_path/'stage-evaluation';out.mkdir()
    first=dict(unit_id='ep8180-f780-f1209-r001-a02',source_episode_id=8180,
        seed=42,valid=True,sequence_success=False,video_ref='videos/first.mp4')
    job=dict(id='stage',kind='b1k2026_websocket',output=str(out),task_id='make_microwave_popcorn',
        stage_protocol='diagnostic-stage-v1',stage_records=[first],native_metrics=[],native_episode_keys=[])
    launch=SimpleNamespace(root=tmp_path,snapshot=lambda:[job])
    class Handler(server.Handler):
        root=tmp_path
        launch_manager=launch
        benchmark_manager=None
    http=server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{http.server_port}'
    request=dict(run='b1k2026/stage',episode_index=1,episode_key='native:'+first['unit_id'])
    try:
        with urlopen(Request(base+'/api/episode-notes',data=json.dumps(dict(request,
                notes='首观测失配，排除验收统计')).encode(),headers={'Content-Type':'application/json'})) as response:
            saved=json.load(response)
        assert saved['notes']=='首观测失配，排除验收统计'
        job['stage_records'].insert(0,dict(first,unit_id='earlier',video_ref='videos/earlier.mp4'))
        directory,rows=episodes.resolve(request['run'],tmp_path,launch,None)
        identity=episodes.target(rows,1,request['episode_key'])
        assert identity['episode_index']==2 and identity['video_file']==first['video_ref']
        assert identity['instance_id']==8180 and identity['task_id']==40
        assert server.episode_notes.read(directory,2,identity)['notes']==saved['notes']
    finally:
        http.shutdown();http.server_close();thread.join(3)


def test_libero_review_reuses_shared_api_but_separates_task_taxonomy_by_suite(tmp_path,monkeypatch):
    monkeypatch.setattr(server.human_review,'STAGE_OPTIONS_PATH',tmp_path/'taxonomy.json')
    output=tmp_path/'libero-evaluation';output.mkdir()
    detail={'job':{'kind':'libero_eval','config':{'suite':'spatial'}},
        'reports':[{'data':{'type':'libero_eval','suite':'spatial',
            'episodes':[{'task':40,'trial':0,'initial_state_index':3,'success':False}]}}]}
    benchmark=SimpleNamespace(root=tmp_path,detail=lambda request:detail,_directory=lambda run:output)
    class Handler(server.Handler):
        root=tmp_path
        benchmark_manager=benchmark
        launch_manager=SimpleNamespace(root=tmp_path,snapshot=lambda:[])
    http=server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{http.server_port}'
    def post(route,value):
        with urlopen(Request(base+route,data=json.dumps(value).encode(),headers={'Content-Type':'application/json'})) as response:
            return json.load(response)
    try:
        data=post('/api/human-review/stages',dict(task_id=40,task_scope='libero:spatial',action='add',label='到达指定物体'))
        stage=data['stages'][0];cause=stage['causes'][0]
        target=dict(run='libero/fixture',episode_index=1,episode_key='task:40:trial:0:initial:3')
        saved=post('/api/human-review',dict(target,review={'reached_stage':stage['id'],'root_cause':cause['id'],
                                                         'specific_reason':cause['notes'][0]['id']}))
        assert saved['task_scope']=='libero:spatial'
        assert server.human_review.stage_options('libero:goal/40')==[]
        assert all(item['id']!=stage['id'] for item in server.human_review.stage_options(40))
        assert post('/api/episode-notes',dict(target,notes='共享备注入口'))['notes']=='共享备注入口'
    finally:
        http.shutdown();http.server_close();thread.join(3)


def test_act_plan_options_exposes_latest_valid_workflow_without_starting(tmp_path):
    directory = tmp_path / 'B1k2026/engineering/act-workbench-integration/workflow'
    directory.mkdir(parents=True)
    plan = {'goal':'ACT acceptance','reason':'test','created_at':'2026-12-12','author':'test',
            'mainline':['train'], 'nodes':[{'id':'train','title':'Train smoke','acceptance':'checkpoint saved','after':[]}]}
    (directory/'plan-v002.json').write_text(json.dumps(plan))
    handler = server.Handler.__new__(server.Handler)
    handler.agent_experiment_root = tmp_path
    result = handler._act_plan_options()
    assert result['ready'] and result['version'] == 'v002'
    assert result['nodes'][0]['id'] == 'train'
    (directory/'plan-v003.json').write_text('{}')
    assert handler._act_plan_options()['ready'] is False
