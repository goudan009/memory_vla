"""CPU-only shared wiring contracts; no workbench submission or GPU calls."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import os
import subprocess

import pytest
import torch

from benchmarks.b1k2026.evaluation.runner import policy_command
from benchmarks.b1k2026.inference import server
from benchmarks.b1k2026.inference.workbench import NativeInferenceManager
from benchmarks.b1k2026.simulation.behavior_takeover import MODELS


def spec(model='train02120k'):
    return dict(version='V_0_0' if model == 'train02120k' else 'V_0_1',
        cwd='/native', argv=['/python', '-u', '/native/scripts/b1k/serve_b1k.py',
            '--control-mode', 'temporal_ensemble', '--port', '5586'],
        session_isolation='connection-v1', method='self_trained',
        task_name='make_microwave_popcorn', gpu_index=3, port=5586,
        control_mode='temporal_ensemble', rtc=False,
        env={'CUDA_VISIBLE_DEVICES': '3'},
        language={'mode': 'task_description', 'text_prompt': 'original task'},
        checkpoint_sha256=MODELS[model][1],
        **({'kinematic_runtime': {'reference': 'unchanged'}} if model == 'train00120k' else {}))


def manager_fixture(tmp_path, monkeypatch, model='train02120k'):
    checkpoint=tmp_path/'checkpoint';checkpoint.mkdir()
    cfg=dict(upstream=tmp_path/'upstream', python=tmp_path/'python', checkpoint=tmp_path/'official')
    launch=SimpleNamespace(root=tmp_path, _v12_config=lambda: cfg,
        _v12_prepare=lambda *args, **kwargs: spec(model))
    manager=NativeInferenceManager(launch)
    monkeypatch.setattr(manager, '_gpus', lambda: [{'index': 3}])
    monkeypatch.setattr('benchmarks.b1k2026.contracts.inspect_inference_checkpoint',
        lambda p: dict(checkpoint_sha256=MODELS[model][1],language_mode='task_description',version=spec(model)['version']))
    request=dict(checkpoint=str(checkpoint),gpu_index=3,port=5586,source_dir=str(cfg['upstream']),
        python_path=str(cfg['python']),task='make_microwave_popcorn',behavior_seed=42)
    return manager,request


@pytest.mark.parametrize('model', list(MODELS))
def test_prepare_command_identity_and_no_allocation(tmp_path, monkeypatch, model):
    manager,request=manager_fixture(tmp_path,monkeypatch,model)
    prepared=manager.prepare(request,check_port=False);s=prepared['serve_spec']
    assert s['behavior_seed']==42
    assert s['behavior_seed_schedule']=='base_seed_plus_control_tick_reset_zero-v1'
    assert s['behavior_seed_output']==str(tmp_path/'Output/B1k2026/engineering/behavior-diagnostics/inference-noise'/MODELS[model][1])
    argv=prepared['argv']
    assert argv[argv.index('--behavior-seed')+1]=='42'
    assert argv[argv.index('--diagnostic-checkpoint-sha')+1]==MODELS[model][1]
    assert not (tmp_path/'Output').exists()
    assert not manager.jobs


@pytest.mark.parametrize('field,value', [('behavior_seed', True),('behavior_seed',None),
    ('behavior_seed',43),('gpu_index',2),('port',5585),('task_name','turning_on_radio'),
    ('checkpoint_sha256','a'*64),('control_mode','receding_horizon'),('rtc',True),
    ('spatial_diagnostics','/trace'),('residual_diagnostic','lambda1'),
    ('session_isolation','legacy'),('env',{'CUDA_VISIBLE_DEVICES':'2'})])
def test_command_rejects_out_of_scope(field,value,tmp_path):
    s=spec();s.update(behavior_seed=42,behavior_seed_output=str(tmp_path));s[field]=value
    with pytest.raises(ValueError,match='behavior seed'):
        policy_command(s)


@pytest.mark.parametrize('seed',[None,True,43,'42'])
def test_prepare_rejects_nonexplicit_seed(tmp_path,monkeypatch,seed):
    manager,r=manager_fixture(tmp_path,monkeypatch);r['behavior_seed']=seed
    with pytest.raises(ValueError,match='behavior seed'):
        manager.prepare(r,check_port=False)


def test_exact_v02_train00120k_behavior_seed_is_scoped_to_a100_zero(tmp_path, monkeypatch):
    from benchmarks.b1k2026.inference.behavior_seed import V02_TRAIN001_20K
    manager, request = manager_fixture(tmp_path, monkeypatch)
    checkpoint = tmp_path / 'checkpoint'
    v02 = spec()
    v02.update(version='V_0_2', checkpoint_sha256=V02_TRAIN001_20K,
               gpu_index=0, port=5591, env={'CUDA_VISIBLE_DEVICES': '0'})
    manager.launch._v12_prepare = lambda *args, **kwargs: dict(v02)
    monkeypatch.setattr(manager, '_gpus', lambda: [{'index': 0}])
    monkeypatch.setattr('benchmarks.b1k2026.contracts.inspect_inference_checkpoint',
        lambda p: dict(checkpoint_sha256=V02_TRAIN001_20K,
                       language_mode='task_description', version='V_0_2'))
    request.update(checkpoint=str(checkpoint), gpu_index=0, port=5591, behavior_seed=42)
    prepared = manager.prepare(request, check_port=False)
    assert prepared['serve_spec']['checkpoint_sha256'] == V02_TRAIN001_20K
    assert prepared['serve_spec']['behavior_seed'] == 42
    assert prepared['argv'][prepared['argv'].index('--behavior-seed') + 1] == '42'
    assert server._seeded_placement(V02_TRAIN001_20K, 0, 5591)
    assert not server._seeded_placement(V02_TRAIN001_20K, 3, 5586)


def test_default_command_and_metadata_unchanged():
    s=spec();argv=policy_command(s)
    assert '--behavior-seed' not in argv
    class Upstream:
        def __init__(self,policy,host,port,metadata):self._metadata=metadata
    cls=server.session_server_class(Upstream,object)
    service=cls(None,metadata={'original':True})
    assert service._metadata==dict(original=True,session_isolation='connection-v1',max_envs_per_service=4)


def test_prepare_default_does_not_gain_behavior_fields(tmp_path,monkeypatch):
    manager,r=manager_fixture(tmp_path,monkeypatch);r.pop('behavior_seed')
    s=manager.prepare(r,check_port=False)['serve_spec']
    assert not any(k.startswith('behavior_seed') for k in s)


def test_actual_hook_connection_reset_noise_jsonl_and_rng(tmp_path):
    from benchmarks.b1k2026.inference.behavior_seed import V02_TRAIN001_20K
    class Wrapper:
        def __init__(self,**kw):
            self.__dict__.update(kw);self.history=[]
        def reset(self):self.history=[]
        def act(self,obs):
            x=torch.randn(1,23);self.history.append(x)
            return sum(self.history)
    class Upstream:
        def __init__(self,policy,host,port,metadata):
            self._policy=policy;self._host=host;self._port=port;self._metadata=metadata
        async def _handler(self,websocket):
            websocket.append(self._policy.act({'real_contract':'CPU test only'}))
            websocket.append(self._policy.act({}))
            self._policy.reset()
            websocket.append(self._policy.act({}))
            websocket.append(self._policy.act({}))
            self._policy.reset()
            websocket.append(self._policy.act({}))
            websocket.append(self._policy.act({}))
    policy=SimpleNamespace(embodiment_tag='R1Pro')
    template=Wrapper(policy=policy,modality_config={},text_prompt='task',control_mode='temporal_ensemble',obs_size=224,action_horizon=16)
    config=dict(seed=42,checkpoint_sha256=V02_TRAIN001_20K,output=str(tmp_path))
    cls=server.session_server_class(Upstream,Wrapper,behavior=config)
    service=cls(template);before=torch.random.get_rng_state().clone();first=[];second=[]
    asyncio.run(service._handler(first));asyncio.run(service._handler(second))
    assert torch.equal(before,torch.random.get_rng_state())
    assert all(torch.equal(a,b) for a,b in zip(first,second))
    assert all(torch.equal(first[i], first[i + 2]) for i in (0, 1, 2, 3))
    assert torch.equal(first[0], first[4]) and torch.equal(first[1], first[5])
    files=sorted(tmp_path.glob('connection-*.jsonl'));assert len(files)==2
    rows=[list(map(json.loads,p.read_text().splitlines())) for p in files]
    assert all([r['request_seed'] for r in rs]==[42,43,42,43,42,43] for rs in rows)
    assert rows[0][0]['noise']==rows[1][0]['noise']
    assert rows[0][0]['connection_id']!=rows[1][0]['connection_id']
    assert all(r['behavior_seed_schedule']=='base_seed_plus_control_tick_reset_zero-v1' for rs in rows for r in rs)
    assert service._metadata['behavior_seed']==42
    assert service._connections==0


def test_behavior_and_other_hooks_cannot_be_combined(tmp_path):
    config=dict(seed=42,checkpoint_sha256=MODELS['train00120k'][1],output=str(tmp_path))
    for extra in [dict(diagnostic=('trace','sha')),dict(residual=('trace','sha','lambda1'))]:
        with pytest.raises(ValueError,match='behavior seed'):
            server.session_server_class(object,object,behavior=config,**extra)


def test_server_cli_consumes_behavior_flags_before_upstream(tmp_path,monkeypatch):
    observed={}
    class Upstream:
        def __init__(self,policy,host,port,metadata):self._metadata=metadata
    ws=SimpleNamespace(WebsocketPolicyServer=Upstream)
    wrapper=SimpleNamespace(B1KPolicyWrapper=object)
    monkeypatch.setitem(sys.modules,'gr00t.eval',SimpleNamespace(eval_b1k_wrapper=wrapper))
    monkeypatch.setitem(sys.modules,'gr00t.policy',SimpleNamespace(websocket_b1k_server=ws))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','3')
    from contextlib import nullcontext
    monkeypatch.setattr('benchmarks.b1k2026.evaluation.server.task_language',lambda *a:nullcontext())
    def run(*args,**kwargs):
        observed['argv']=list(sys.argv)
        observed['metadata']=ws.WebsocketPolicyServer(None)._metadata
    monkeypatch.setattr(server.runpy,'run_path',run)
    monkeypatch.setattr(sys,'argv',['server','--official-script','/native/serve.py',
        '--text-prompt','original task','--behavior-seed','42','--behavior-seed-output',str(tmp_path),
        '--diagnostic-checkpoint-sha',MODELS['train02120k'][1],
        '--port','5586','--control-mode','temporal_ensemble'])
    server.main()
    assert observed['argv']==['/native/serve.py','--port','5586','--control-mode','temporal_ensemble']
    assert observed['metadata']['behavior_seed']==42
    assert observed['metadata']['behavior_seed_schedule']==server.BEHAVIOR_SEED_SCHEDULE
    assert ws.WebsocketPolicyServer is Upstream
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('override',[['--behavior-seed','43'],['--port','5585'],
    ['--control-mode','receding_horizon'],['--residual-diagnostic','lambda1']])
def test_server_cli_rejects_scope_before_native_import(tmp_path,monkeypatch,override):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','3')
    monkeypatch.setattr(sys,'argv',['server','--official-script','/native/serve.py',
        '--text-prompt','original task','--behavior-seed','42','--behavior-seed-output',str(tmp_path),
        '--diagnostic-checkpoint-sha',MODELS['train02120k'][1],
        '--port','5586','--control-mode','temporal_ensemble',*override])
    with pytest.raises(ValueError,match='behavior seed'):server.main()


def test_real_hook_exception_restores_rng_and_connection_slot(tmp_path):
    class Wrapper:
        def __init__(self,**kw):self.__dict__.update(kw)
        def reset(self):pass
        def act(self,obs):torch.randn(3);raise RuntimeError('native failure')
    class Upstream:
        def __init__(self,policy,host,port,metadata):
            self._policy=policy;self._host=host;self._port=port;self._metadata=metadata
        async def _handler(self,ws):self._policy.act({})
    template=Wrapper(policy=SimpleNamespace(embodiment_tag='R1Pro'),modality_config={},
        text_prompt='task',control_mode='temporal_ensemble',obs_size=224,action_horizon=16)
    cls=server.session_server_class(Upstream,Wrapper,behavior=dict(seed=42,
        checkpoint_sha256=MODELS['train02120k'][1],output=str(tmp_path)))
    service=cls(template);rng=torch.random.get_rng_state().clone();randn=torch.randn
    with pytest.raises(RuntimeError,match='native failure'):asyncio.run(service._handler(None))
    assert service._connections==0
    assert torch.equal(rng,torch.random.get_rng_state()) and torch.randn is randn


def test_v00_script_bootstraps_own_source_without_pythonpath(tmp_path):
    # Reject before any native/model import; python -I omits repository paths.
    result=subprocess.run([sys.executable,'-I',str(Path(server.__file__).resolve()),
        '--official-script','/not-executed.py','--text-prompt','task',
        '--behavior-seed','43','--behavior-seed-output',str(tmp_path),
        '--diagnostic-checkpoint-sha',MODELS['train02120k'][1],
        '--port','5586','--control-mode','temporal_ensemble'],
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='3'),capture_output=True,text=True)
    assert result.returncode!=0
    assert 'ValueError: behavior seed requires the registered original checkpoint and seed42' in result.stderr
    assert 'ModuleNotFoundError' not in result.stderr
