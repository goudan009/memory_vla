import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.b1k2026.simulation import paired_door_speed as p


def test_frozen_prepare_reuses_exact_native_assets(monkeypatch,tmp_path):
    assert p.MAX_STEPS==1455 and p.END-p.BEGIN==429
    change=['benchmarks/b1k2026/simulation/paired_door_speed.py',
            'benchmarks/b1k2026/evaluation/isaac_stage_backend.py']
    for name in ['test_file.py',*change]:
        target=tmp_path/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(b'native source')
    req=dict(api='strict test fixture', mode=p.MODE)
    def base(manager, request):
        assert request==dict(req,mode=p.p1.MODE)
        return dict(source_files=['test_file.py'],config={},stages=[dict(
            spec=dict(requests=dict(requests=[dict(source_episode_id=8180)]),seed=42))])
    monkeypatch.setattr(p.p1,'prepare',base)
    plan=p.prepare(SimpleNamespace(root=tmp_path),req)
    assert plan['config']['mode']==p.MODE
    spec=plan['stages'][0]['spec']
    assert spec['modes']==[p.MODE] and spec['seed']==42 and spec['max_actions']==1455
    assert all(path in spec['source_sha256'] for path in change)


def test_body_tangent_rotates_and_wraps_yaw():
    a=np.zeros(21);a[2]=math.pi/2
    b=a.copy();b[1]=.025
    assert np.allclose(p.diff_q(a,b)[:3],[.75,0,0])
    a[2]=math.pi-.005
    b=a.copy();b[2]=-math.pi+.005;b[3]=.01
    assert np.allclose(p.diff_q(a,b)[2:4],[.3,.3])


class Link:
    def __init__(self,path):
        self.prim_path=path


class Contact:
    def __init__(self, rows, cols, pairs):
        self.rows,self.cols,self.pairs=rows,cols,pairs

    def get_contact_matrix_shape(self,scene):
        return (len(self.rows),len(self.cols))

    def get_contact_row_indices(self,scene, links):
        return np.array([0 for x in links if x in self.rows])

    def get_contact_col_indices(self,scene, links):
        return np.array([0 for x in links if x in self.cols])

    def get_contact_pairs(self,scene, query, targets, *, current_only):
        assert current_only is True
        return {(x.prim_path,y.prim_path) for x in query for y in targets
                if (x.prim_path,y.prim_path) in self.pairs}


def test_contacts_need_both_finger_coverage_and_allow_reverse_contact():
    a,b,d=[Link(s) for s in ('a','b','door')]
    assert p.door_contact_state(Contact({a},{d},()), 0,[a,b],d) is None
    assert p.door_contact_state(Contact({a,b},{d},()),0,[a,b],d) is False
    api=Contact({a,d},{d,b},{('door','b')})
    assert p.door_contact_state(api,0,[a,b],d) is True


def test_measured_speed_summary_keeps_joint_and_base_channels_separate():
    rows=[dict(base_velocity=[.2,0,0],joint_velocity=[2.]+[0.]*17,error_m=.003,
        error_rad=.02,door_contact=True,open=True,door_rad=1.55) for _ in range(18)]
    measured=p.summarize(rows,0,18,np.ones(21))
    assert measured['goal_held'] and measured['joint_peak']==2
    assert measured['joints_at_or_over_limit_ticks']==18
    assert measured['all_channel_index']==3 and measured['all_channel_max_p95']==2
    rows[-3]['door_contact']=None
    rows[-2]['door_rad']=1.
    measured=p.summarize(rows,0,18,np.ones(21))
    assert not measured['contact_known'] and measured['contact_fraction'] is None
    assert not measured['goal_held']
