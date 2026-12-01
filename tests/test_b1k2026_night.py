"""Unattended submissions remain bounded, deduplicated and checkpoint-specific."""
import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
SPEC=importlib.util.spec_from_file_location('night',Path(__file__).parents[1]/'scripts/b1k2026_night_20261201.py')
M=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class Fake:
    def __init__(self): self.calls=[]
    def api(self,method,path,body):
        self.calls.append((method,path,body))
        return {'ready':True,'id':'real-job'}


def patrol(tmp_path,monkeypatch,state=None):
    monkeypatch.setattr(M,'DIRECTORY',tmp_path)
    p=M.Patrol(Fake(),state or {})
    p.resources={'gpus':[{'index':0,'free_mib':30000}]}
    return p


def test_ambiguous_submission_is_never_resent(tmp_path,monkeypatch):
    p=patrol(tmp_path,monkeypatch,{'actions':{'x':{'state':'sending'}}})
    assert not p.mutate('x','/api/training/start',{},'/api/training/preview')
    assert not p.w.calls


def test_validation_reuses_matching_sha_and_existing_attempt(tmp_path,monkeypatch):
    p=patrol(tmp_path,monkeypatch)
    cp={'path':'/cp','sha':'abc','step':2000}
    d={'validation':[{'passed':True,'checkpoint':'/cp','checkpoint_sha256':'abc'}]}
    assert not p.validate('run',d,cp)
    d={'validation_jobs':[{'config':{'checkpoint':'/cp'},'status':'failed'}]}
    assert not p.validate('run',d,cp)
    assert not p.w.calls


def test_validation_binds_hash_and_has_preview_before_start(tmp_path,monkeypatch):
    p=patrol(tmp_path,monkeypatch)
    cp={'path':'/cp','sha':'abc','step':2000}
    d={'validation':[{'passed':True,'checkpoint':'/cp','checkpoint_sha256':'old'}]}
    assert p.validate('run',d,cp)
    assert [x[1] for x in p.w.calls]==['/api/training/validation-preview','/api/training/validation-start']
    assert p.w.calls[-1][2]['expected_checkpoint_sha256']=='abc'
    assert not p.validate('run',d,cp)


def test_unvalidated_and_stage_models_do_not_get_closed_loop(tmp_path,monkeypatch):
    p=patrol(tmp_path,monkeypatch)
    p.launches=[]
    p.details={n:{'checkpoints':[{'path':'/stage','sha':'stage','step':2000}]} for n in (6,7,8)}
    p.new_closed_loop()
    p.details={5:{'checkpoints':[{'path':'/full','sha':'full','step':2000}]}}
    p.new_closed_loop()
    assert not p.w.calls


def test_summary_keeps_incomplete_window_and_actual_shard_change():
    detail={'job':{'state':'running'},'metrics':[
        {'step':1,'flow_loss':{'total':1},'dataset_cursor':{'epoch':0,'shard':0}},
        {'step':17,'flow_loss':{'total':.5},'dataset_cursor':{'epoch':0,'shard':1}}]}
    d=M.summarize(detail)
    assert d['shard_switch_observed']
    assert d['windows'][0]['complete'] is False
    assert d['windows'][0]['loss'] is None
    assert d['windows'][0]['flow_loss']['total']==.75


def test_patrol_only_finishes_after_valid_rounds_and_service_release(tmp_path,monkeypatch):
    p=patrol(tmp_path,monkeypatch)
    p.inference=[]
    p.details={}
    for n in (5,6,7,8):
        cps=[{'path':f'/{n}/{s}','sha':f'{n}-{s}','step':s} for s in (2000,4000,6000)]
        p.details[n]={'job':{'state':'complete'},'checkpoints':cps,'validation':[
            {'passed':True,'checkpoint':c['path'],'checkpoint_sha256':c['sha']} for c in cps]}
    p.state['actions']={f'stride8-step{s}-evaluation':{'result':{'id':str(s)}} for s in (2000,4000,6000)}
    metrics=[{'instance_id':i,'rollout_id':r,'steps':4857,'success':False} for i in (301,302) for r in range(5)]
    p.launches=[{'id':i,'state':'complete','native_metrics':list(metrics)} for i in
                ('56ac5af61a60','9b74a2809c8f','aa3048f2f69f','2000','4000','6000')]
    assert p.all_done()
    p.launches[1]['native_metrics'].pop()
    assert not p.all_done()
    p.launches[1]['native_metrics']=list(metrics)
    p.inference=[{'port':8062,'state':'ready'}]
    assert not p.all_done()


def test_bag_validation_waits_for_assigned_gpu(tmp_path,monkeypatch):
    p=patrol(tmp_path,monkeypatch)
    p.resources={'gpus':[{'index':0,'free_mib':1000},{'index':2,'free_mib':70000}]}
    cp={'path':'/bag','sha':'abc','step':2000}
    assert not p.validate(M.RUNS[8],{},cp)
    assert not p.w.calls


def test_door_validation_uses_only_gpu1_and_previews_hash(tmp_path,monkeypatch):
    p=patrol(tmp_path,monkeypatch)
    cp={'path':'/door','sha':'door-sha','step':2000}
    p.resources={'gpus':[{'index':0,'free_mib':70000},{'index':1,'free_mib':1000}]}
    assert not p.validate(M.RUNS[6],{},cp)
    assert not p.w.calls
    p.resources['gpus'][1]['free_mib']=70000
    assert p.validate(M.RUNS[6],{},cp)
    assert [x[1] for x in p.w.calls]==['/api/training/validation-preview','/api/training/validation-start']
    assert p.w.calls[-1][2]['gpu']==1
    assert p.w.calls[-1][2]['expected_checkpoint_sha256']=='door-sha'
