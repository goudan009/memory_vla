from workbench.experiments.evaluation_ledger import annotate,coverage,describe

def job(uid,n,state,valid,planned=10,**extra):
    return dict(id=uid,folder=f'Output/B1k2026/v0/v00/train012/step010000/eval/task040/eval{n:03d}',
                started_at=f'2026-12-13 10:{n:02d}:00',state=state,rollouts=planned,
                native_metrics=[dict(valid=True,success=False) for _ in range(valid)],
                result_ready=bool(valid),**extra)

def test_release_empty_engineering_attempt_without_moving_valid_identity(tmp_path):
    path=tmp_path/'ledger.json'
    a=job('a',1,'complete',10)
    b=job('b',2,'running',0)
    c=job('c',3,'running',0)
    def assign(rows):return {r['id']:r for r in annotate(rows,path)}
    first=assign([c,b,a])
    assert [first[k]['evaluation_number'] for k in ('a','b','c')]==[1,2,3]
    b=dict(b,state='failed')
    d=job('d',4,'running',0)
    second=assign([a,b,c,d])
    assert second['b']['evaluation_number'] is None
    assert second['b']['display_evaluation_name'].startswith('工程记录')
    assert second['c']['evaluation_number']==3
    assert second['d']['evaluation_number']==2
    assert second['a']['evaluation_category']=='complete'
    assert assign([d,c,b,a])==second

def test_partial_and_unknown_are_not_erased(tmp_path):
    rows=[job('p',1,'failed',3),job('z',2,'paused',0),
          job('u',3,'failed',0,detail_error='metadata missing'),
          job('e',4,'complete',10,engineering_smoke=True)]
    by={r['id']:r for r in annotate(rows,tmp_path/'ledger.json')}
    assert by['p']['evaluation_category']=='partial'
    assert by['p']['evaluation_number']==1
    assert by['z']['evaluation_number'] is None
    assert by['u']['evaluation_category']=='unverified'
    assert by['u']['evaluation_number']==2
    assert by['e']['evaluation_number'] is None


def test_native_validity_requires_explicit_boolean_and_reports_unknown(tmp_path):
    row = job('mixed', 8, 'complete', 0, planned=4)
    row.update(result_ready=True, native_metrics=[
        {'valid': True, 'success': True},
        {'valid': False, 'success': False},
        {'success': False},
        {'valid': 'true', 'success': True},
    ])
    described = describe(row)
    assert described['valid_episodes'] == 1
    assert described['invalid_episodes'] == 1
    assert described['validity_unknown_episodes'] == 2
    assert described['evaluation_category'] == 'unverified'
    assert described['evaluation_family'] is None

def test_stage_valid_units_not_recorded_or_success_count(tmp_path):
    row=job('a',1,'paused',0,stage_protocol='diagnostic-stage-v1',
            stage_plan={'selection':{'stage_ids':['task040_1967bff4ce71']},'door_condition':'closed','stage_budget_steps':4000,'bundle_job':'capture'},
            stage_summary={'units':[{'valid':1,'invalid':3,'success':0}],'planned_units':4,'recorded_units':4})
    assert describe(row)['valid_episodes']==1
    # The recorded denominator remains one valid unit, even though this
    # four-unit historical attempt is intentionally archived.
    assert describe(row)['evaluation_category']=='archived'
    assert describe(row)['evaluation_archive_reason']=='short_evaluation'
    assert describe(row)['evaluation_purpose']=='抓袋 · 门关闭干预'
    annotated=annotate([row],tmp_path/'ledger.json')
    plans=[{'id':'p','run':'r','config':{'scope':'stage','episodes':4,'door_condition':'closed'},'items':{'1':{'step':10000,'state':'review','evaluation_id':'a'},'2':{'step':20000,'state':'waiting_checkpoint'},'3':{'step':30000,'state':'cancelled'}}}]
    cells=coverage(annotated,plans)
    assert len(cells)==2 and cells[0]['valid']==1
    assert cells[1]['valid'] is None and cells[1]['job_id'] is None


def test_stage_family_is_display_only_and_keeps_frozen_batches(tmp_path):
    from copy import deepcopy
    def batch(uid,n,seeds,adapter='a',source='b',mux=None,intervention=None,envs=1):
        req={'stage_selection':{'stage_ids':['task040_8f4e844fcf43'],'execution':'independent'},
             'seed':seeds[0],'rollouts':len(seeds),'stage_budget_steps':858,'native_diagnostics':False}
        if mux is not None: req['action_mux']=mux
        if intervention is not None: req['stage_gripper_intervention']=intervention
        plan={'protocol':'diagnostic-stage-v1','selection':req['stage_selection'],
              'bundle_job':'capture','bundle_sha256':'c'*64,'checkpoint_sha256':'d'*64,
              'registry_sha256':'e'*64,'task_prompt':'open','source_sha256':{'stage.py':source*64},
              'door_completion':{'protocol':'demonstrated-door-angle-v1','tolerance_rad':.03},
              'stage_gripper_intervention':intervention,
              'units':[dict(seed=seed,execution='independent',source_episode_id=8180,start_frame=780,
                            end_frame_exclusive=1209,state_ref='registered-state',
                            stages=[{'stage_id':'task040_8f4e844fcf43','occurrence_id':'skill_1'}],hold_steps=3,
                            budgets={'skill_1':858},stage_gripper_intervention=intervention) for seed in seeds]}
        if envs>1: plan['environments']=[{} for _ in range(envs)]
        return job(uid,n,'complete',len(seeds),planned=len(seeds),stage_protocol='diagnostic-stage-v1',
                   stage_plan=plan,request=req,task_id='make_microwave_popcorn',checkpoint_sha256='d'*64,
                   policy_identity={'adapter_source':'/snapshot/'+adapter*64,'source':{'revision':'r'},
                                    'control_mode':'temporal_ensemble'},
                       stage_summary={'units':[{'valid':len(seeds),'invalid':0,'success':0}],'planned_units':len(seeds),
                                      'recorded_units':len(seeds)})
    a=batch('a',1,list(range(23,28)))
    b=batch('b',2,list(range(28,38)),envs=2)
    c=batch('c',3,list(range(38,44)),adapter='f',source='f')
    mux=batch('m',4,list(range(23,27)),mux={'enabled':True,'mode':'all_model',
                                            'thresholds':{'gripper_open_confirm_ticks':0}})
    anti=batch('n',5,list(range(23,27)),mux={'enabled':True,'mode':'all_model',
                                            'thresholds':{'gripper_open_confirm_ticks':2}})
    retry=batch('r',6,list(range(23,27)),intervention={'mode':'empty_retry','hold_ticks':12})
    oracle=batch('o',7,list(range(23,27)),intervention={'mode':'oracle_release','release_angle_deg':25,'hold_ticks':12})
    raw=deepcopy([a,b,c,mux,anti,retry,oracle])
    path=tmp_path/'ledger.json'
    rows=annotate([a,b,c,mux,anti,retry,oracle],path)
    assert [a,b,c,mux,anti,retry,oracle]==raw
    fam={x['id']:x['evaluation_family'] for x in rows}
    assert fam['a']['id']==fam['b']['id']==fam['c']['id']
    assert fam['a']['protocol_batch']!=fam['c']['protocol_batch']
    assert fam['a']['environment_count']==1 and fam['b']['environment_count']==2
    assert len({fam[x]['id'] for x in ('a','m','n','r','o')})==5
    assert fam['m']['label'].endswith('N=0') and fam['n']['label'].endswith('N=2')
    assert all(v['display_only'] for v in fam.values())
    assert '续跑' not in fam['a']['label'] and 'success' not in fam['a']
    before={x['id']:x['display_evaluation_name'] for x in rows}
    assert {x['id']:x['display_evaluation_name'] for x in annotate(list(reversed(raw)),path)}==before

    # The actual catalog only retains compact policy/plan fields, but the
    # producer computes a verified family before stripping frozen metadata.
    from workbench.experiments.evaluation_ledger import stage_family_from_summary
    compact=deepcopy(a)
    compact['evaluation_family']=stage_family_from_summary(a,a['stage_summary'])
    compact.pop('request')
    compact['policy_identity']={'control_mode':'temporal_ensemble'}
    compact['stage_plan']={'selection':a['stage_plan']['selection']}
    assert describe(compact)['evaluation_family']==fam['a']
    assert describe(dict(compact,detail_error='missing'))['evaluation_family'] is None
    assert stage_family_from_summary(a,{'units':[{'valid':'5'}]}) is None
    pose=deepcopy(a)
    pose['stage_plan']['stage_base_pose']=dict(forward_m=.1,left_m=0.,yaw_deg=0.)
    assert stage_family_from_summary(pose,a['stage_summary']) is None
    pose['evaluation_family']=fam['a']
    assert describe(pose)['evaluation_family'] is None

    # Missing identity, ambiguous seeds and explicit smoke stay ungrouped.
    no_req=deepcopy(a);no_req.pop('request')
    bad=deepcopy(a);bad['stage_plan']['units'][1]['seed']=bad['stage_plan']['units'][0]['seed']
    smoke=deepcopy(a);smoke['engineering_smoke']=True
    mismatch=deepcopy(a);mismatch['policy_identity']['checkpoint_sha256']='f'*64
    parallel=deepcopy(a);parallel['policy_identities']=[{'checkpoint_sha256':'f'*64}]
    for row in (no_req,bad,smoke,mismatch,parallel):
        assert describe(row)['evaluation_family'] is None
    diagnostic=deepcopy(a);diagnostic.update(engineering_smoke=True,research_denominator_eligible=False)
    diagnostic['request']['engineering_only']=True
    assert describe(diagnostic)['evaluation_family']['legacy_engineering_only'] is True
    short=deepcopy(diagnostic)
    for u in short['stage_plan']['units']: u['budgets']['skill_1']=30
    assert describe(short)['evaluation_family'] is None
    explicit=deepcopy(diagnostic);explicit['request']['engineering_smoke']=True
    assert describe(explicit)['evaluation_family'] is None


def test_navigation_observation_is_engineering_not_score_or_family(tmp_path):
    from workbench.experiments.evaluation_ledger import (
        NAVIGATION_OBSERVATION_MODE, stage_experiment_family, stage_family_from_summary)
    mode=NAVIGATION_OBSERVATION_MODE
    summary=dict(protocol='diagnostic-stage-v1',navigation_observation_mode=mode,
        navigation_observation=dict(eligible_valid=2,actual_steps=[2418,900],completed_budget=1,
                                    native_terminated=1,research_denominator_eligible=False),
        units=[dict(valid=2,success=0,success_rate=None)],stages=[],transitions=[],
        planned_units=2,recorded_units=2,remaining_units=0)
    row=job('window',1,'complete',0,stage_protocol='diagnostic-stage-v1',
            navigation_observation_mode=mode,
            stage_plan=dict(selection=dict(stage_ids=['task040_a0a78df61be3','task040_8f4e844fcf43']),
                            navigation_observation_mode=mode,bundle_job='capture'),
            stage_summary=summary,engineering_smoke=True,
            evaluation_family=dict(display_only=True,label='must not survive',id='1'*64,
                                   protocol_batch='2'*64,adapter='3'*64,seeds=[1,2],
                                   environment_count=1,legacy_engineering_only=True))
    row['result_ready']=True
    d=describe(row)
    assert d['evaluation_category']=='engineering' and d['evaluation_archive_reason'] is None
    assert d['valid_episodes']==2 and d['planned_episodes']==2
    assert d['evaluation_budget_steps']==2418 and '观察' in d['evaluation_purpose']
    assert d['evaluation_family'] is None
    assert stage_experiment_family(row,valid=2) is None
    assert stage_family_from_summary(row,summary) is None
    a=annotate([row],tmp_path/'ledger.json')[0]
    assert a['evaluation_number'] is None and a['display_evaluation_name'].startswith('工程记录')
    pending=dict(row,stage_summary=None,result_ready=False,state='running')
    assert describe(pending)['valid_episodes']==0
    broken=dict(row,detail_error='invalid receipt')
    assert describe(broken)['valid_episodes'] is None
