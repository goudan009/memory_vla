import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.b1k2026.evaluation.behavior_batch import bind_terminal
from benchmarks.b1k2026.simulation.behavior_capture import inner_face_center, inner_support_center


def test_terminal_binding_rejects_unknown_and_changed_source(tmp_path):
    h=dict(event='unit_start',unit_id='u',seed=43,checkpoint_sha256='a'*64)
    t=tmp_path/'u.jsonl'
    t.write_text('\n'.join(json.dumps(x) for x in [h,dict(event='restored',state_ref='state'),dict(event='step')]))
    r=dict(unit_id='u',valid=True,source_episode_id=8187,state_ref='state',seed=43,steps=1,stages=[dict(status='success')])
    u=dict(unit_id='u',source_episode_id=8187,state_ref='state',seed=43)
    p=tmp_path/'stage_diagnostics.json'
    d=dict(records=[r],plan=dict(units=[u],checkpoint_sha256='a'*64))
    p.write_text(json.dumps(d))
    assert bind_terminal(t,p,'a'*64)['record']['valid']
    r['valid']=None;p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='invalid terminal'):bind_terminal(t,p,'a'*64)
    r['valid']=True;u['seed']=42;p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='invalid terminal'):bind_terminal(t,p,'a'*64)


def test_actual_planar_face_not_link_origin():
    box=np.array([[x,y,z] for x in [-.02,.02] for y in [-.03,.03] for z in [-.1,0]])
    center,n=inner_face_center(box,[0,1,0],'min')
    assert n==4
    assert center==pytest.approx([0,-.03,-.05])
    with pytest.raises(ValueError,match='planar'):
        inner_face_center([[0,0,0],[1,1,1],[2,2,2]],[0,1,0],'max')


def test_curved_support_feature_does_not_invent_a_plane():
    points=[[0,0,0],[1,.2,0],[0,.3,1],[-1,.1,0]]
    center,n=inner_support_center(points,[0,1,0],'max')
    assert n==1
    assert center==pytest.approx([0,.3,1])
    with pytest.raises(ValueError,match='planar'):
        inner_face_center(points,[0,1,0],'max')


def test_real_history_thirty_terminal_bindings():
    root=Path(__file__).resolve().parents[1]
    path=root/'Output/B1k2026/engineering/behavior-diagnostics/historical-v001/manifest.json'
    if not path.exists():pytest.skip('local history not available in generic CI')
    manifest=json.loads(path.read_text())
    assert manifest['errors']==[]
    assert all(c['valid']==10 for c in manifest['counts'].values())
    assert len(manifest['paired'])==30
    for row in manifest['inventory']:
        if row['included']:
            assert len(row['trace_sha256'])==64


def test_verified_frequency_for_all_actual_history():
    root=Path(__file__).resolve().parents[1]
    folder=root/'Output/B1k2026/engineering/behavior-diagnostics/historical-v001'
    if not folder.exists():pytest.skip('real local evidence is not in generic CI')
    reports=[json.loads(p.read_text()) for p in folder.glob('*-81*.json')]
    assert len(reports)==30
    assert all(r['frequency_evidence']['control_hz']==30 for r in reports)
    assert all(r['summary']['websocket_to_step_action_max_abs']==0 for r in reports)
    assert all(r['summary']['physical_contact_rate'] is None for r in reports)
    assert all(r['summary']['min_grasp_distance_m'] is None for r in reports)
    assert sum(r['summary']['control_steps'] for r in reports)==22957
