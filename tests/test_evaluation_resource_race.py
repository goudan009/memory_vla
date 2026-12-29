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


def test_stage_warm_gate_uses_current_native_step_not_previous_unit(tmp_path):
    import os, time, json
    from workbench.jobs.auto_evaluation import simulation_warmed
    from benchmarks.b1k2026.evaluation.runner import _publish_stage_attempt
    stage=dict(selection=dict(execution='independent',stage_ids=['task040_8f4e844fcf43']),units=[{'unit_id':'one'}])
    row=dict(output=str(tmp_path),stage_plan=stage)
    progress='STAGE_PROGRESS {"tick":120,"elapsed_s":44,"mean_seconds":{"infer":0.2}}\n'
    start='STAGE_MILESTONE {"event":"unit_start","tick":0}\n'
    log=tmp_path/'evaluator.log'
    runner=tmp_path/'runner.json'
    assert not simulation_warmed(row)
    log.write_text(start+progress)
    runner.write_text('{"state":"ready"}')
    assert not simulation_warmed(row)  # legacy runner cannot bind progress
    # Simulate runner restart over an existing crashed log with stale positive progress.
    _publish_stage_attempt(tmp_path, {'state':'ready'}, os.getpid(), log.stat())
    log.touch()
    assert not simulation_warmed(row)
    with log.open('a') as f: f.write('new startup prose\n')
    assert not simulation_warmed(row)
    with log.open('a') as f: f.write(start+progress)
    assert simulation_warmed(row)
    metadata=json.loads(runner.read_text())
    for state in ('starting','complete','failed','paused'):
        runner.write_text(json.dumps(dict(metadata,state=state)))
        assert not simulation_warmed(row)
    runner.write_text(json.dumps(metadata))
    assert simulation_warmed(dict(row,environment_count=1))
    assert not simulation_warmed(dict(row,stage_plan={'selection':stage['selection']}))
    for marker in ('unit_start','restored','policy_reset','unit_stop','backend_error'):
        with log.open('a') as f: f.write('STAGE_MILESTONE '+json.dumps(dict(event=marker,tick=0))+'\n')
        assert not simulation_warmed(row)
        with log.open('a') as f: f.write(progress)
        assert simulation_warmed(row)
    for tail in ('STAGE_PROGRESS {"tick":0}\n','STAGE_PROGRESS {bad\n','STAGE_MILESTONE {bad\n'):
        with log.open('a') as f: f.write(tail)
        assert not simulation_warmed(row)
        with log.open('a') as f: f.write(progress)
    with log.open('a') as f: f.write('STAGE_MILESTONE ')
    assert not simulation_warmed(row)  # incomplete append cannot authorize
    with log.open('a') as f: f.write('\n'+start+progress)
    assert simulation_warmed(row)
    # Simulate exact PID reuse / child exit and overwritten logfile.
    runner.write_text(json.dumps(dict(metadata,stage_attempt=dict(metadata['stage_attempt'],start_ticks=metadata['stage_attempt']['start_ticks']+1))))
    assert not simulation_warmed(row)
    runner.write_text(json.dumps(metadata))
    os.utime(log,(time.time()-100,time.time()-100))
    assert not simulation_warmed(row)
    log.rename(tmp_path/'old.log')
    log.write_text(start+progress)
    assert not simulation_warmed(row)
    # Full evaluator has its own unchanged legacy marker contract.
    assert not simulation_warmed(dict(output=str(tmp_path),environment_count=1))
    log.write_text('first_native_step_completed\n')
    assert simulation_warmed(dict(output=str(tmp_path),environment_count=1))


def test_stage_warm_gate_requires_every_registered_environment(tmp_path):
    import os
    from workbench.jobs.auto_evaluation import simulation_warmed
    from benchmarks.b1k2026.evaluation.runner import _publish_stage_attempt
    stage=dict(selection=dict(execution='continuous',stage_ids=['nav','door']),
               environments=[dict(output='env01'),dict(output='env02')])
    row=dict(output=str(tmp_path),stage_plan=stage,environment_count=2)
    for name in ('env01','env02'):
        root=tmp_path/name; root.mkdir()
        (root/'evaluator.log').touch()
        _publish_stage_attempt(root, {'state':'ready'}, os.getpid(), (root/'evaluator.log').stat())
    progress='STAGE_PROGRESS {"tick":12}\n'
    reset='STAGE_MILESTONE {"event":"policy_reset","tick":0}\n'
    (tmp_path/'env01'/'evaluator.log').write_text(progress)
    assert not simulation_warmed(row)
    (tmp_path/'env02'/'evaluator.log').write_text(progress+reset)
    assert not simulation_warmed(row)
    with (tmp_path/'env02'/'evaluator.log').open('a') as f: f.write(progress)
    assert simulation_warmed(row)
    assert simulation_warmed(dict(row,stage_plan={'selection':stage['selection']}))
    assert not simulation_warmed(dict(row,stage_plan=dict(stage,environments=[dict(output='env02'),dict(output='env01')])))
    assert not simulation_warmed(dict(row,stage_plan=dict(stage,environments=42)))
    assert not simulation_warmed(dict(row,environment_count=1))


def test_stage_warm_gate_rejects_exited_child_and_new_attempt(tmp_path):
    import subprocess, sys
    from benchmarks.b1k2026.evaluation.runner import _publish_stage_attempt
    from workbench.jobs.auto_evaluation import simulation_warmed
    row=dict(output=str(tmp_path),environment_count=1,stage_plan=dict(selection=dict(execution='independent',stage_ids=['door'])))
    log=tmp_path/'evaluator.log'; log.touch()
    with subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)']) as child:
        try:
            _publish_stage_attempt(tmp_path, {'state':'ready'}, child.pid, log.stat())
            log.write_text('STAGE_PROGRESS {"tick":12}\n')
            assert simulation_warmed(row)
        finally:
            child.terminate(); child.wait()
    assert not simulation_warmed(row)
    with subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)']) as child:
        try:
            _publish_stage_attempt(tmp_path, {'state':'ready'}, child.pid, log.stat())
            with log.open('a') as f: f.write('starting retry\n')
            assert not simulation_warmed(row)
            with log.open('a') as f: f.write('STAGE_PROGRESS {"tick":1}\n')
            assert simulation_warmed(row)
        finally:
            child.terminate(); child.wait()


def test_stage_warm_gate_compact_single_endpoint_wrapper(tmp_path):
    import os, json
    from benchmarks.b1k2026.evaluation.runner import _publish_stage_attempt
    from workbench.jobs.auto_evaluation import simulation_warmed
    root=tmp_path/'env01'; root.mkdir(); log=root/'evaluator.log'; log.touch()
    row=dict(output=str(tmp_path),environment_count=1,stage_plan=dict(selection=dict(execution='independent',stage_ids=['door'])))
    _publish_stage_attempt(root, {'state':'ready'}, os.getpid(), log.stat())
    log.write_text('STAGE_PROGRESS {"tick":12}\n')
    assert not simulation_warmed(row)  # orphaned old child directory is insufficient
    receipt=tmp_path/'runner.json'
    receipt.write_text(json.dumps(dict(state='starting',parallel_environments=[dict(output=str(root),pid=os.getpid())])))
    assert simulation_warmed(row)
    receipt.write_text(json.dumps(dict(state='starting',parallel_environments=[dict(output=str(tmp_path/'other'),pid=os.getpid())])))
    assert not simulation_warmed(row)
