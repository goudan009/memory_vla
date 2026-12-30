from workbench.jobs.auto_evaluation import reserve_pipeline_resources, transient_sim_gpu_failure
from workbench.jobs.evaluation_pipeline import _safe_sim_rejection

def test_submitted_pipeline_reserves_gpu_even_before_catalog_sees_job():
    p=dict(state="submitted",evaluation_id="new",request=dict(device="local",evaluation=dict(gpu_index=0)))
    def reserve(rows):
        cat=dict(startup_sim_gpus=set(),startup_inference_gpus=set(),startup_ports=set())
        reserve_pipeline_resources(cat,[p],rows)
        return cat["startup_sim_gpus"]
    assert reserve([])=={0}
    assert reserve([dict(id="new",state="running")])=={0}
    assert reserve([dict(id="new",state="paused")])==set()
    assert reserve([dict(id="new",state="complete")])==set()

def test_only_pre_spawn_gpu_rejection_is_safe():
    p=dict(state="failed",error_phase="evaluation_start",error_type="ValueError",
           message="该 GPU 已有工作台评估，请选择另一张 GPU 或等待结束")
    assert transient_sim_gpu_failure(p) and _safe_sim_rejection(p)
    for wrong in (dict(evaluation_id="exists"),dict(error_phase="evaluation_receipt"),
                  dict(message="unknown failure")):
        assert not transient_sim_gpu_failure(dict(p,**wrong))
        assert not _safe_sim_rejection(dict(p,**wrong))


def test_old_missing_receipt_does_not_permanently_reserve_gpu():
    cat=dict(startup_sim_gpus=set(),startup_inference_gpus=set(),startup_ports=set())
    p=dict(state="submitted",evaluation_id="historical",updated_at="2000-01-01 00:00:00",
           request=dict(device="local",evaluation=dict(gpu_index=1)))
    reserve_pipeline_resources(cat,[p],[])
    assert not cat["startup_sim_gpus"]
    reserve_pipeline_resources(cat,[p],[dict(id="historical",state="running")])
    assert cat["startup_sim_gpus"]=={1}

def test_video_stride_does_not_drop_physics_ticks(monkeypatch):
    import sys
    from types import SimpleNamespace
    from benchmarks.b1k2026.evaluation.isaac_stage_backend import IsaacStageBackend
    monkeypatch.setitem(sys.modules,"torch",SimpleNamespace(isfinite=lambda a:SimpleNamespace(all=lambda:True)))
    class Action:
        shape=(23,)
        def unsqueeze(self,d): return self
        def detach(self): return self
        def cpu(self): return self
        def tolist(self): return [0]*23
    ticks=[];frames=[]
    evaluator=SimpleNamespace(num_envs=1,instance_eval_states=[SimpleNamespace(video_writer=object())],
        _apply_actions=lambda *args:(ticks.append(1) or [False],[False],None),
        _write_video=lambda state:frames.append(len(ticks)))
    import benchmarks.b1k2026.inference.action_safety as action_safety
    monkeypatch.setattr(action_safety, "clamp_position_targets", lambda action: (action, 0))
    backend=IsaacStageBackend(evaluator,None,None,None,task_prompt="test",render=lambda:None,video_stride=6)
    for _ in range(12):
        assert backend.step(Action()) is False
    assert len(ticks)==12
    assert frames==[1,6,12]
    assert backend.timing["step"][0]==12


def test_startup_reservation_released_only_after_all_workers_step(tmp_path):
    root = tmp_path / "eval"
    for i in (1, 2):
        (root / f"env{i:02d}").mkdir(parents=True)
    p = dict(state="submitted", evaluation_id="job",
             request=dict(device="local", evaluation=dict(gpu_index=0)))
    row = dict(id="job", state="running", output=str(root), environment_count=2)
    def reserved():
        cat = dict(startup_sim_gpus=set(), startup_inference_gpus=set(), startup_ports=set())
        reserve_pipeline_resources(cat, [p], [row])
        return cat["startup_sim_gpus"]
    assert reserved() == {0}
    (root / "env01" / "evaluator.log").write_text("first_native_step_completed")
    assert reserved() == {0}
    (root / "env02" / "evaluator.log").write_text("first_native_step_completed")
    assert reserved() == set()

def _registered_stage_warm_fixture(tmp_path, monkeypatch, *, count=1, chunk=False):
    """CPU fixture with exact frozen plans and fake proc filesystem evidence."""
    import json
    from pathlib import Path
    from workbench.jobs import auto_evaluation,benchmarks
    root=tmp_path/'eval';root.mkdir()
    proc_root=tmp_path/'proc';proc_root.mkdir()
    workers=[]
    def fake_process(pid,start,children,argv=None,log=None):
        proc=proc_root/str(pid);proc.mkdir()
        (proc/'task'/str(pid)).mkdir(parents=True)
        (proc/'task'/str(pid)/'children').write_text(' '.join(str(c) for c in children))
        (proc/'cmdline').write_bytes(b'\0'.join(x.encode() for x in (argv or ['runner']))+b'\0')
        if log:
            (proc/'fd').mkdir()
            (proc/'fd'/'1').symlink_to(log)
    def stage(folder,slot):
        sha='a'*64
        sp=dict(protocol='diagnostic-stage-v1',checkpoint_sha256=sha,units=[dict(unit_id='u'+str(slot))])
        if chunk:sp['stage_chunk_ack']=True
        es=dict(num_envs=1,output=str(folder),instance_indices=[slot],seed=42+slot,stage_plan=sp)
        if chunk:es.update(stage_chunk_ack=True,stage_chunk_sha256='d'*64)
        spec=folder/'stage-native-spec.json'
        argv=['python','-u','-m','benchmarks.b1k2026.evaluation.stage_native','--spec',str(spec),'--output',str(folder)]
        native_spec=dict(stage_plan=sp)
        if chunk:native_spec['stage_chunk_sha256']=es['stage_chunk_sha256']
        spec.write_text(json.dumps(native_spec))
        (folder/'runner.json').write_text(json.dumps(dict(state='ready',checkpoint_sha256=sha,
            instance_indices=[slot],evaluation_seed=42+slot,evaluator_argv=argv)))
        log=folder/'evaluator.log';log.touch()
        fake_process(101+slot,2,[],argv,log)
        workers.append((folder,es))
        return sp,es
    fake_process(100,1,list(range(101,101+count)))
    if count==1:
        sp,es=stage(root,0)
        plan=dict(stage_plan=sp,evaluator=es)
    else:
        parallel=[];envs=[]
        for slot in range(count):
            child=root/f'env{slot+1:02d}';child.mkdir()
            sp,es=stage(child,slot)
            parallel.append(dict(output=str(child),eval_spec=es))
            envs.append(dict(output=child.name,plan=sp))
        plan=dict(stage_plan=dict(sp,environments=envs),evaluator=es,parallel_environments=parallel)
    plan.update(kind='b1k2026_websocket',stage_protocol='diagnostic-stage-v1',
        job_id='job',output=str(root),checkpoint_sha256='a'*64)
    (root/'job.json').write_text(json.dumps(plan))
    monkeypatch.setattr(benchmarks,'process_start',lambda pid:'1' if pid==100 else '2' if 101<=pid<101+count else None)
    monkeypatch.setattr(auto_evaluation,'Path',lambda v:proc_root if v=='/proc' else Path(v))
    return root,dict(plan,pid=100,process_start='1'),workers

def test_registered_stage_warm_single_and_all_parallel_workers(tmp_path,monkeypatch):
    import json
    from workbench.jobs.auto_evaluation import simulation_warmed
    root,row,workers=_registered_stage_warm_fixture(tmp_path,monkeypatch,count=2)
    mark='STAGE_MILESTONE '+json.dumps(dict(event='first_native_step_completed',tick=1))+'\n'
    first,second=(p/'evaluator.log' for p,_ in workers)
    first.write_text(mark)
    assert not simulation_warmed(row)
    second.write_text('STAGE_PROGRESS '+json.dumps(dict(tick=0,elapsed_s=20,mean_seconds={'observe':.1,'infer':.1})))
    assert not simulation_warmed(row)
    second.write_text(mark)
    assert simulation_warmed(row)
    assert not simulation_warmed(dict(row,environment_count=1))
    assert not simulation_warmed(dict(row,process_start='0'))

def test_single_registered_stage_legacy_positive_step_and_fresh_identity(tmp_path,monkeypatch):
    import json
    from workbench.jobs.auto_evaluation import simulation_warmed
    root,row,workers=_registered_stage_warm_fixture(tmp_path,monkeypatch)
    mark='STAGE_PROGRESS '+json.dumps(dict(tick=63,elapsed_s=47,mean_seconds={'observe':.1,'infer':.2,'step':.3}))
    log=root/'evaluator.log'
    for bad in ('first_native_step_completed', 'STAGE_MILESTONE {"event":"restored","tick":0}',
                'STAGE_PROGRESS {"tick":63}', 'STAGE_PROGRESS {"tick":true,"elapsed_s":3,"mean_seconds":{"observe":1,"infer":1}}'):
        log.write_text(bad);assert not simulation_warmed(row)
    log.write_text(mark)
    assert simulation_warmed(row)  # no environment_count; num_envs=1 is frozen
    plan=json.loads((root/'job.json').read_text())
    for changed in (dict(plan,resume_history=[{'at':'old'}]),dict(plan,job_id='another'),
                    dict(plan,evaluator=dict(plan['evaluator'],num_envs=2))):
        (root/'job.json').write_text(json.dumps(changed));assert not simulation_warmed(row)
    (root/'job.json').write_text(json.dumps(plan))
    (root/'stage_crash_recovery.json').write_text('{}')
    assert not simulation_warmed(row)

def test_registered_K16_requires_actual_committed_first_ack(tmp_path,monkeypatch):
    import json
    from workbench.jobs.auto_evaluation import simulation_warmed
    root,row,workers=_registered_stage_warm_fixture(tmp_path,monkeypatch,chunk=True)
    (root/'evaluator.log').write_text('STAGE_MILESTONE {"event":"first_native_step_completed","tick":1}\n')
    assert not simulation_warmed(row)
    path=root/'stage_chunk_applied'/'u0.jsonl';path.parent.mkdir()
    ack=dict(event='stage_chunk_applied',dispatch_status='client_application_acknowledged',
        connection_id='a'*32,epoch=1,tick=1,control_tick=1,chunk_index=0,execution_steps=16,
        a_final=[0.]*23,a_applied=[0.]*23)
    for wrong in (dict(ack,dispatch_status='sent'),dict(ack,control_tick=0),dict(ack,a_applied=[1.]*23),
                  dict(ack,connection_id=None),dict(ack,connection_id='not-native'),dict(ack,epoch=None),
                  dict(ack,epoch=0),dict(ack,epoch=True),dict(ack,tick=None),dict(ack,tick=0),dict(ack,tick=True),
                  dict(ack,a_applied=[False]*23),dict(ack,a_final=[False]*23),
                  dict(ack,a_final=[float('nan')]*23,a_applied=[float('nan')]*23),
                  dict(ack,a_applied=[0.]*22,a_final=[0.]*22)):
        path.write_text(json.dumps(wrong)+'\n')
        assert not simulation_warmed(row)
    path.write_text(json.dumps(ack))
    assert not simulation_warmed(row)  # incomplete append is not a committed row
    path.write_text(json.dumps(ack)+'\n')
    assert simulation_warmed(row)
    real=path.parent.rename(root/'prior_ack')
    path.parent.symlink_to(real,target_is_directory=True)
    assert not simulation_warmed(row)


def test_native_stage_warm_marker_after_apply_only(monkeypatch,capsys):
    import sys
    from types import SimpleNamespace
    from benchmarks.b1k2026.evaluation.isaac_stage_backend import IsaacStageBackend
    from benchmarks.b1k2026.evaluation.stage_native import emit_native_stage_warm_marker
    from benchmarks.b1k2026.inference import action_safety
    monkeypatch.setitem(sys.modules,"torch",SimpleNamespace(isfinite=lambda a:SimpleNamespace(all=lambda:True)))
    class Action:
        shape=(23,)
        def unsqueeze(self,d):return self
        def detach(self):return self
        def cpu(self):return self
        def tolist(self):return [0]*23
    events=[]
    def fail(*a):
        events.append('native attempted');raise RuntimeError('no committed ACK')
    evaluator=SimpleNamespace(num_envs=1,instance_eval_states=[SimpleNamespace(video_writer=None)],_apply_actions=fail)
    monkeypatch.setattr(action_safety,'clamp_position_targets',lambda a:(a,0))
    backend=IsaacStageBackend(evaluator,None,None,None,task_prompt='t',render=lambda:None,
        record_event=lambda event,**k:emit_native_stage_warm_marker(event,backend.control_ticks))
    import pytest
    with pytest.raises(Exception,match='no committed ACK'):backend.step(Action())
    for event in ('restored','policy_reset','inferred'):
        emit_native_stage_warm_marker(event,1)
    assert 'first_native_step_completed' not in capsys.readouterr().out
    evaluator._apply_actions=lambda *a:(events.append('native+ACK returned') or [False],[False],None)
    assert backend.step(Action()) is False
    assert events==['native attempted','native+ACK returned']
    assert 'first_native_step_completed' in capsys.readouterr().out
    backend.step(Action())
    assert 'first_native_step_completed' not in capsys.readouterr().out


def test_native_concurrent_admission_keeps_two_slot_and_memory_gates(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from pathlib import Path
    import sys,pytest
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation/scripts'))
    from groot_web_launch import LaunchManager
    from benchmarks.b1k2026.evaluation import auto_evaluation as adapter
    from workbench.jobs import auto_evaluation
    manager=LaunchManager(tmp_path,log_root=tmp_path/'logs')
    root,peer,_=_registered_stage_warm_fixture(tmp_path,monkeypatch)
    # Actual launcher admission; replace Popen and GPU inventory only.
    plan=dict(kind='b1k2026_websocket',instances={'0':[0]},gpus=[0],output=str(tmp_path/'new'))
    manager.prepare=lambda req:dict(plan=plan)
    manager._start_prepared=lambda *a:'accepted'
    manager.jobs=[dict(plan=dict(peer,instances={'0':[0]}),process=SimpleNamespace(pid=100,poll=lambda:None),process_start='1',gpus={'0'})]
    monkeypatch.setattr(adapter,'local_gpus',lambda:[dict(index=0,used_mb=12*1024,total_mb=48*1024)])
    with pytest.raises(ValueError,match='仍在初始化'):manager.start({})
    (root/'evaluator.log').write_text('STAGE_MILESTONE {"event":"first_native_step_completed","tick":1}')
    assert manager.start({})=='accepted'
    manager.jobs[0]['plan']['instances']['0']=[0,1]
    with pytest.raises(ValueError,match='已有工作台评估'):manager.start({})
    manager.jobs[0]['plan']['instances']['0']=[0]
    monkeypatch.setattr(adapter,'local_gpus',lambda:[dict(index=0,used_mb=40*1024,total_mb=48*1024)])
    with pytest.raises(ValueError,match='46 GiB'):manager.start({})
