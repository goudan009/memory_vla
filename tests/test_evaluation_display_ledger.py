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
