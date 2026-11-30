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
    p.details={7:{'checkpoints':[{'path':'/stage','sha':'stage','step':2000}]}}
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
