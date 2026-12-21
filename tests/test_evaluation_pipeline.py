"""Test the server-owned submission with fake policy and evaluation managers; no GPU calls."""
import json
import threading
import time

import pytest

from workbench.jobs.evaluation_pipeline import EvaluationPipeline


class Policy:
    bind_host = 'policy.test'

    def __init__(self, states=('loading', 'ready'), sha='expected'):
        self.states = iter(states)
        self.state = 'loading'
        self.sha = sha
        self.starts = 0

    def prepare(self, request):
        return {'serve_spec': {'task_name': request['task'], 'method': 'self_trained',
                               'language': {'mode': 'task_description'}, 'checkpoint_sha256': self.sha}}

    def start(self, request):
        self.starts += 1
        return {'host': self.bind_host, 'port': request['port'], 'pid': 42, 'start_ticks': 123, 'checkpoint': request['checkpoint']}

    def snapshot(self):
        self.state = next(self.states, self.state)
        return {'jobs': [{'pid': 42, 'port': 8033, 'start_ticks': 123, 'state': self.state}]}


class Evaluation:
    def __init__(self, policy=None):
        self.policy = policy
        self.starts = 0

    def prepare(self, request):
        if self.policy is not None:
            assert self.policy.state == 'ready'
        return {}

    def start(self, request):
        self.starts += 1
        return {'id': 'eval123', 'state': 'running'}


def request(new=True):
    return {'id': 'pipe_test_12345', 'benchmark': 'b1k2026', 'device': 'local',
            'inference_device': 'local' if new else None,
            'inference': {'checkpoint': '/checkpoint', 'port': 8033, 'task': 'make_microwave_popcorn'} if new else None,
            'evaluation': {'benchmark': 'b1k2026', 'use_existing_policy': True, 'task': 'make_microwave_popcorn',
                           'model_role': 'self_trained', 'language_mode': 'task_description',
                           'checkpoint_sha256': 'expected', 'policy_host': 'policy.test', 'policy_port': 8033}}


def build(tmp_path, policy, evaluator):
    return EvaluationPipeline(tmp_path, threading.RLock(), lambda *_: policy, lambda *_: evaluator,
                              lambda: None, timeout=.5, interval=.01)


def finished(pipeline):
    end = time.monotonic() + 2
    while time.monotonic() < end:
        rows = pipeline.snapshot('b1k2026')
        if rows and rows[0]['state'] in ('failed', 'submitted', 'interrupted'):
            return rows[0]
        time.sleep(.01)
    raise AssertionError('pipeline did not terminate')


def test_one_click_waits_for_service_and_deduplicates(tmp_path):
    policy = Policy()
    ev = Evaluation(policy)
    pipe = build(tmp_path, policy, ev)
    req = request()
    pipe.submit(req)
    pipe.submit(req)
    job = finished(pipe)
    assert job['state'] == 'submitted', job
    assert job['evaluation_id'] == 'eval123'
    assert (policy.starts, ev.starts) == (1, 1)
    assert json.loads((tmp_path / (req['id'] + '.json')).read_text())['state'] == 'submitted'


def test_reuse_does_not_start_another_service(tmp_path):
    policy, ev = Policy(), Evaluation()
    pipe = build(tmp_path, policy, ev)
    pipe.submit(request(False))
    assert finished(pipe)['state'] == 'submitted'
    assert (policy.starts, ev.starts) == (0, 1)


@pytest.mark.parametrize('states,sha,expected_starts', [(('failed',), 'expected', 1), (('loading',), 'wrong', 0), (('loading',), 'expected', 1)])
def test_failed_loading_or_identity_never_starts_evaluation(tmp_path, states, sha, expected_starts):
    policy = Policy(states, sha)
    ev = Evaluation(policy)
    pipe = build(tmp_path, policy, ev)
    pipe.submit(request())
    assert finished(pipe)['state'] == 'failed'
    assert policy.starts == expected_starts
    assert ev.starts == 0


def test_restart_does_not_replay_pending_request(tmp_path):
    req = request()
    (tmp_path / (req['id'] + '.json')).write_text(json.dumps({'id': req['id'], 'benchmark': req['benchmark'], 'state': 'loading', 'request': req}))
    policy, ev = Policy(), Evaluation()
    pipe = build(tmp_path, policy, ev)
    assert finished(pipe)['state'] == 'interrupted'
    assert pipe.submit(req)['state'] == 'interrupted'
    assert (policy.starts, ev.starts) == (0, 0)


def test_rejects_wrong_endpoint(tmp_path):
    pipe = build(tmp_path, Policy(), Evaluation())
    req = request()
    req['evaluation']['policy_port'] = 8034
    with pytest.raises(ValueError):
        pipe.submit(req)


def test_inference_family_selects_the_matching_policy_manager(tmp_path):
    generic, act = Policy(), Policy()
    selected = []

    def inference_for(device, benchmark, method_family=None):
        selected.append(method_family)
        return act if method_family == 'ACT' else generic

    pipe = EvaluationPipeline(
        tmp_path,
        threading.RLock(),
        inference_for,
        lambda *_: Evaluation(act),
        lambda: None,
        timeout=.5,
        interval=.01,
    )
    req = request()
    req['inference']['method_family'] = 'ACT'
    pipe.submit(req)
    assert finished(pipe)['state'] == 'submitted'
    assert selected == ['ACT']


def saved_pipeline(tmp_path, state='failed', **values):
    req = request()
    row = dict(id=req['id'], benchmark=req['benchmark'], state=state, request=req, **values)
    (tmp_path / (req['id'] + '.json')).write_text(json.dumps(row))
    return build(tmp_path, Policy(), Evaluation()), row


@pytest.mark.parametrize('state', ['failed', 'interrupted'])
def test_delete_receipt_persists_without_touching_artifacts_or_replaying(tmp_path, state):
    pipe, row = saved_pipeline(tmp_path, state)
    artifact = tmp_path / 'checkpoint-and-evaluation-evidence.txt'
    artifact.write_text('preserved')
    target = dict(id=row['id'], benchmark=row['benchmark'])
    preview = pipe.delete(dict(target, preview=True))
    assert pipe.snapshot(row['benchmark']) == [row]
    result = pipe.delete(dict(target, confirm=True, expected_revision=preview['expected_revision']))
    assert result['deleted'] is True
    assert pipe.snapshot(row['benchmark']) == []
    restored = build(tmp_path, Policy(), Evaluation())
    assert restored.snapshot(row['benchmark']) == []
    assert artifact.read_text() == 'preserved'
    assert restored.records[row['id']]['previous_state'] == state
    with pytest.raises(ValueError, match='已删除'):
        restored.submit(row['request'])


@pytest.mark.parametrize('state,evaluation_id', [
    ('queued', None), ('loading', None), ('submitted', 'eval123'),
    ('failed', 'eval123'), ('interrupted', 'eval123'),
])
def test_delete_rejects_live_or_evaluation_linked_receipts(tmp_path, state, evaluation_id):
    pipe, row = saved_pipeline(tmp_path, 'failed', evaluation_id=evaluation_id)
    # Set the current state after loading to avoid restart recovery changing it.
    pipe._update(row['id'], state=state)
    before = pipe.snapshot(row['benchmark'])
    with pytest.raises(ValueError, match='仅可删除'):
        pipe.delete(dict(id=row['id'], benchmark=row['benchmark'], preview=True))
    assert pipe.snapshot(row['benchmark']) == before


def test_delete_requires_current_preview_confirmation_and_benchmark(tmp_path):
    pipe, row = saved_pipeline(tmp_path)
    target = dict(id=row['id'], benchmark=row['benchmark'])
    with pytest.raises(ValueError, match='找不到'):
        pipe.delete(dict(target, benchmark='b1k', preview=True))
    with pytest.raises(ValueError, match='尚未确认'):
        pipe.delete(target)
    preview = pipe.delete(dict(target, preview=True))
    with pytest.raises(ValueError, match='尚未确认'):
        pipe.delete(dict(target, expected_revision=preview['expected_revision']))
    pipe._update(row['id'], message='new status evidence')
    with pytest.raises(ValueError, match='已变化'):
        pipe.delete(dict(target, confirm=True, expected_revision=preview['expected_revision']))
    assert pipe.snapshot(row['benchmark'])[0]['state'] == 'failed'


def test_delete_save_failure_keeps_visible_record(tmp_path, monkeypatch):
    pipe, row = saved_pipeline(tmp_path)
    target = dict(id=row['id'], benchmark=row['benchmark'])
    preview = pipe.delete(dict(target, preview=True))
    def fail_save(_):
        raise OSError('disk unavailable')
    monkeypatch.setattr(pipe, '_save', fail_save)
    with pytest.raises(OSError):
        pipe.delete(dict(target, confirm=True, expected_revision=preview['expected_revision']))
    assert pipe.snapshot(row['benchmark']) == [row]
    assert build(tmp_path, Policy(), Evaluation()).snapshot(row['benchmark']) == [row]


def test_delete_http_contract(tmp_path):
    from http.client import HTTPConnection
    from http.server import ThreadingHTTPServer
    from workbench.api.server import Handler

    pipe, row = saved_pipeline(tmp_path)
    class IsolatedHandler(Handler):
        evaluation_pipeline = pipe
        def log_message(self, *_):
            pass
    http = ThreadingHTTPServer(('127.0.0.1', 0), IsolatedHandler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    def call(method, path, payload=None, **headers):
        conn = HTTPConnection('127.0.0.1', http.server_port, timeout=5)
        try:
            conn.request(method, path, json.dumps(payload) if payload is not None else None,
                         headers={'Content-Type': 'application/json', **headers})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()
    try:
        status, value = call('GET', '/api/launch/pipeline?benchmark=b1k2026')
        assert status == 200 and value['management']['delete'] is True
        target = dict(id=row['id'], benchmark=row['benchmark'])
        status, _ = call('POST', '/api/launch/pipeline/delete', dict(target, preview=True), Origin='https://foreign.test')
        assert status == 400
        status, preview = call('POST', '/api/launch/pipeline/delete', dict(target, preview=True))
        assert status == 200 and preview['id'] == row['id']
        status, value = call('POST', '/api/launch/pipeline/delete', dict(target, confirm=True, expected_revision=preview['expected_revision']))
        assert status == 200 and value['deleted'] is True
        assert call('GET', '/api/launch/pipeline?benchmark=b1k2026')[1]['jobs'] == []
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)


def test_temporary_policy_reaping_honors_queue_active_and_persistent(tmp_path):
    class Manager:
        def __init__(self):
            self.stopped = []
            self.rows = [
                dict(pid=101, start_ticks=201, host='a100', port=5580,
                     state='ready', lifecycle='temporary', created_epoch=100,
                     checkpoint='/run/step005000/checkpoint', checkpoint_sha256='sha',
                     serve_spec=dict(training_identity=dict(run_id='run', optimizer_step=5000))),
                dict(pid=102, start_ticks=202, host='a100', port=5581,
                     state='ready', lifecycle='persistent', created_epoch=100,
                     checkpoint='/other', checkpoint_sha256='other'),
            ]
        def snapshot(self):
            return dict(jobs=self.rows)
        def stop(self, identity):
            self.stopped.append(identity)
            for row in self.rows:
                if row['pid'] == identity['pid']:
                    row['state'] = 'stopping'
    m = Manager()
    pipe = build(tmp_path, Policy(), Evaluation())
    policy = dict(host='a100', port=5580, external_process=dict(pid=101, start_ticks=201))
    evaluation = dict(id='e1', state='running', kind='b1k2026_websocket',
                      policy_identity=policy)
    plan = dict(run='run', items={'5000': dict(step=5000, state='waiting_resources')})
    pipe.reap_managed_services(lambda: m, lambda: [evaluation], lambda: [plan], now=1000)
    assert not m.stopped
    evaluation['state'] = 'complete'
    pipe.reap_managed_services(lambda: m, lambda: [evaluation], lambda: [plan], now=1000)
    assert not m.stopped
    plan['items']['5000']['state'] = 'complete'
    pipe.reap_managed_services(lambda: m, lambda: [evaluation], lambda: [plan], now=1000)
    assert m.stopped == [dict(pid=101, start_ticks=201, port=5580, checkpoint='/run/step005000/checkpoint')]


def test_act_pipeline_reaps_a_temporary_service_through_the_act_manager(tmp_path):
    class Manager:
        bind_host = '127.0.0.1'

        def __init__(self):
            self.stopped = []
            self.rows = [dict(
                pid=101, start_ticks=201, host='127.0.0.1', port=5591,
                state='ready', lifecycle='temporary', evaluation_owned=True,
                checkpoint='/run/checkpoints/000100/pretrained_model',
                checkpoint_sha256='act-sha',
                serve_spec=dict(training_identity=dict(
                    run_id='b1k2026__act__task40__engineering001',
                    optimizer_step=100,
                )),
            )]

        def snapshot(self):
            return dict(jobs=self.rows)

        def stop(self, identity):
            self.stopped.append(identity)
            self.rows[0]['state'] = 'stopping'

    manager = Manager()
    selected = []

    def inference_for(device, benchmark, method_family=None):
        selected.append(method_family)
        return manager

    pipe = EvaluationPipeline(
        tmp_path, threading.RLock(), inference_for, lambda *_: Evaluation(),
        lambda: None, timeout=.5, interval=.01,
    )
    service = dict(host='127.0.0.1', port=5591, pid=101, start_ticks=201)
    pipe.records['act-pipeline'] = dict(
        id='act-pipeline', benchmark='b1k2026', state='submitted', evaluation_id='eval',
        service=dict(
            service, owned=True,
            checkpoint='/run/checkpoints/000100/pretrained_model',
        ),
        request=dict(
            inference_device='local',
            inference=dict(method_family='ACT'),
            evaluation=dict(policy_host='127.0.0.1', policy_port=5591),
        ),
    )
    evaluation = dict(
        id='eval', state='complete', kind='b1k2026_websocket',
        policy_identity=service,
    )
    pipe.reap_native_services(lambda: [evaluation])
    assert selected == ['ACT']
    assert manager.stopped == [dict(
        pid=101, start_ticks=201, port=5591,
        checkpoint='/run/checkpoints/000100/pretrained_model',
    )]


def test_temporary_policy_startup_grace_and_unclassified_legacy(tmp_path):
    class Manager:
        def __init__(self):
            self.stopped = []
        def snapshot(self):
            return dict(jobs=[
                dict(pid=101, start_ticks=201, host='a100', port=5580, state='ready',
                     lifecycle='temporary', created_epoch=100, checkpoint='/run'),
                dict(pid=102, start_ticks=202, host='a100', port=5581, state='ready',
                     checkpoint='/legacy')])
        def stop(self, identity):
            self.stopped.append(identity)
    m = Manager()
    pipe = build(tmp_path, Policy(), Evaluation())
    pipe.reap_managed_services(lambda: m, lambda: [], lambda: [], now=150)
    assert not m.stopped
    pipe.reap_managed_services(lambda: m, lambda: [], lambda: [], now=1000)
    assert [s['pid'] for s in m.stopped] == [101]


def test_old_pipeline_on_reused_port_does_not_hold_new_service(tmp_path):
    pipe = build(tmp_path, Policy(), Evaluation())
    new = dict(host='a100', port=5580, pid=102, start_ticks=202)
    old = dict(service=dict(host='a100', port=5580, pid=101, start_ticks=201),
               request=dict(evaluation=dict(policy_host='a100', policy_port=5580)))
    assert not pipe._pipeline_uses_service(old, new)
    old.pop('service')
    assert pipe._pipeline_uses_service(old, new)  # unknown identity remains conservative


def test_bound_eval_does_not_keep_all_duplicate_services(tmp_path):
    pipe = build(tmp_path, Policy(), Evaluation())
    service = dict(checkpoint_sha256='sha', serve_spec=dict(training_identity=dict(run_id='run', optimizer_step=5000)))
    plan = dict(run='run', items={'5000': dict(step=5000, state='evaluating',
                checkpoint_sha256='sha', evaluation_id='bound')})
    assert not pipe._pending_weight(service, lambda: [plan])
    plan['items']['5000']['state'] = 'waiting_resources'
    assert pipe._pending_weight(service, lambda: [plan])


def test_combined_pipeline_overrides_stale_persistent_default(tmp_path):
    class RecordingPolicy(Policy):
        def start(self, request):
            self.lifecycle = request.get("lifecycle")
            return super().start(request)
    policy = RecordingPolicy()
    pipe = build(tmp_path, policy, Evaluation())
    req = request()
    req["inference"]["lifecycle"] = "persistent"
    pipe.submit(req)
    assert finished(pipe)["state"] == "submitted"
    assert policy.lifecycle == "temporary"


def test_direct_temporary_diagnostic_service_reaped(tmp_path):
    class Manager:
        stopped = []
        def snapshot(self):
            return {"jobs": [dict(pid=5, start_ticks=6, host="a100", port=5582,
                checkpoint="/diagnostic", state="ready", lifecycle="temporary",
                created_epoch=100, serve_spec={"spatial_diagnostics":{}})]}
        def stop(self, identity):
            self.stopped.append(identity)
    m = Manager()
    pipe = build(tmp_path, Policy(), Evaluation())
    pipe.reap_managed_services(lambda:m, lambda:[], lambda:[], lambda:True, now=1000)
    assert not m.stopped
    pipe.reap_managed_services(lambda:m, lambda:[], lambda:[], lambda:False, now=1000)
    assert [s["pid"] for s in m.stopped] == [5]


def test_reaper_checks_additional_manager_even_if_native_fails(tmp_path):
    pipe = build(tmp_path, Policy(), Evaluation())
    checked = threading.Event()
    def fail():
        raise ValueError("native unavailable")
    class Manager:
        def snapshot(self):
            checked.set()
            return {"jobs":[]}
    pipe.start_reaper(lambda:[], interval=.01, managed_manager=fail,
                      additional_managers=[lambda:Manager()])
    try:
        assert checked.wait(1)
    finally:
        pipe.close()


def test_uncertain_receipt_never_claimed_submitted_or_replayed(tmp_path):
    class LostReceipt(Evaluation):
        def start(self,request):
            self.starts+=1
            return {"state":"running"}
    ev=LostReceipt()
    pipe=build(tmp_path,Policy(),ev)
    req=request(False)
    pipe.submit(req)
    job=finished(pipe)
    assert job["state"]=="failed" and job["error_phase"]=="evaluation_receipt"
    assert pipe.submit(dict(req,id="pipe_test_second_123"))["id"]==req["id"]
    assert ev.starts==1
    # Different seed is independent work, not global blockage.
    other=dict(req,id="pipe_test_third_123",evaluation=dict(req["evaluation"],seed=43))
    assert pipe.submit(other)["id"]==other["id"]

def test_reaper_health_exposes_backend_failure(tmp_path):
    pipe=build(tmp_path,Policy(),Evaluation())
    pipe._reaper_observe("pipeline")
    pipe._reaper_observe("managed_0",ValueError("inventory unavailable"))
    result=pipe.reaper_snapshot()
    assert result["state"]=="degraded" and result["checks"]["managed_0"]["error"]=="inventory unavailable"
    pipe._reaper_observe("managed_0")
    assert pipe.reaper_snapshot()["state"]=="checked"


@pytest.mark.parametrize("state,user_paused,expected", [
    ("review",False,True), ("failed",False,True), ("paused",True,False),
    ("resume_queued",True,False), ("resume_submitting",True,False)])
def test_historical_paused_evaluation_no_longer_pins_temporary_service(tmp_path,state,user_paused,expected):
    class Manager:
        def __init__(self):
            self.stopped=[]
        def snapshot(self):
            return dict(jobs=[dict(pid=101,start_ticks=201,host="a100",port=5580,
                state="ready",lifecycle="temporary",evaluation_owned=True,
                checkpoint="/run/step005000/checkpoint",checkpoint_sha256="sha",
                serve_spec=dict(training_identity=dict(run_id="run",optimizer_step=5000)))])
        def stop(self,identity):
            self.stopped.append(identity)
    m=Manager()
    pipe=build(tmp_path,Policy(),Evaluation())
    policy=dict(host="a100",port=5580,external_process=dict(pid=101,start_ticks=201))
    evaluation=dict(id="old",state="paused",kind="b1k2026_websocket",policy_identity=policy)
    plan=dict(run="run",items={"5000":dict(step=5000,state=state,user_paused=user_paused,checkpoint_sha256="sha")})
    pipe.reap_managed_services(lambda:m,lambda:[evaluation],lambda:[plan],now=1000)
    assert bool(m.stopped)==expected


@pytest.mark.parametrize("mode,expected", [
    ("official_stage_failure_trace", [101, 102]),
    ("official_state_capture", [101, 102]),
    ("native_spatial_capture", [102]),
    ("unknown_policy_mode", []),
])
def test_diagnostic_reaping_is_scoped_to_actual_consumers(tmp_path, mode, expected):
    class Manager:
        def __init__(self):
            self.stopped = []
        def snapshot(self):
            return {"jobs": [dict(pid=pid, start_ticks=pid+1, host="a100",
                port=port, checkpoint="/run/"+str(pid), state="ready",
                lifecycle="temporary", created_epoch=100)
                for pid, port in ((101,5585),(102,5586))]}
        def stop(self, identity):
            self.stopped.append(identity["pid"])
    m=Manager()
    pipe=build(tmp_path, Policy(), Evaluation())
    consumers=[dict(kind="b1k2026_stage_restore",
        config=dict(mode=mode, host="a100", port=5585))]
    pipe.reap_managed_services(lambda:m, lambda:[], lambda:[],
                               lambda:consumers, now=1000)
    assert m.stopped == expected


@pytest.mark.parametrize("state", ["submitted", "failed", "interrupted"])
def test_terminal_evaluation_overrides_stale_pipeline_protection(tmp_path, state):
    pipe=build(tmp_path, Policy(), Evaluation())
    row=dict(state=state, evaluation_id="e1", error_phase="evaluation_receipt")
    assert pipe._pipeline_active(row, {}, {"complete", "failed"})
    assert pipe._pipeline_active(row, {"e1":dict(state="running")}, {"complete", "failed"})
    assert not pipe._pipeline_active(row, {"e1":dict(state="complete")}, {"complete", "failed"})


def test_idle_reaper_skips_consumer_inventory(tmp_path):
    pipe=build(tmp_path,Policy(),Evaluation())
    def unexpected():
        raise AssertionError("idle reaper read consumers")
    class Manager:
        def snapshot(self):
            return {"jobs":[{"state":"stopped"},{"state":"ready","lifecycle":"persistent"}]}
    pipe.reap_managed_services(Manager,unexpected,unexpected,unexpected)
    assert pipe.reaper_snapshot()["decisions"]["managed"]["consumer_scan"]=="not_needed"


@pytest.mark.parametrize("variant,expect_stop",[
    ("orphan",True),("runner_session_alive",False),("inventory_error",False),
    ("remote",False),("recent",False),("missing_token",False),
    ("still_running",False),("waiting_checkpoint",False),("persistent",False),
])
def test_old_missing_local_evaluation_does_not_pin_verified_orphan(tmp_path,monkeypatch,variant,expect_stop):
    import time
    pipe=build(tmp_path,Policy(),Evaluation())
    m=type("Manager",(),{})()
    stopped=[]
    service=dict(pid=101,start_ticks=201,host="a100",port=5580,state="ready",
                 lifecycle="persistent" if variant=="persistent" else "temporary",
                 created_epoch=100,checkpoint="/run/step005000/checkpoint",checkpoint_sha256="sha")
    m.snapshot=lambda:dict(jobs=[service])
    m.stop=lambda identity:stopped.append(identity)
    now=time.time()
    eid="0123456789ab"
    old=dict(id="old",benchmark="b1k2026",state="submitted",evaluation_id=eid,
             updated_at=time.strftime("%Y-%m-%d %H:%M:%S",time.localtime(now-(30 if variant=="recent" else 1200))),
             request=dict(device="a6000" if variant=="remote" else "local",evaluation=dict(policy_host="a100",policy_port=5580)),
             service={**service,"owned":True},
             receipt=dict(id=eid,kind="b1k2026_websocket",state="running",pid=4000,
                          process_start=None if variant=="missing_token" else "2009000",
                          command="python /p/evaluation/scripts/run_v12_b1k2026.py --parallel-specs []"))
    pipe.records["old"]=old
    def inventory():
        if variant=="inventory_error":
            raise PermissionError("process table inaccessible")
        return {4000} if variant=="runner_session_alive" else {2}
    monkeypatch.setattr(pipe,"_live_local_sessions",inventory)
    live=[dict(id=eid,state="running",policy_identity=service)] if variant=="still_running" else []
    plans=[dict(items={"5000":dict(state="waiting_checkpoint",checkpoint_sha256="sha")})] if variant=="waiting_checkpoint" else []
    pipe.reap_managed_services(lambda:m,lambda:live,lambda:plans,now=now)
    assert bool(stopped)==expect_stop
    if expect_stop:
        assert pipe.reaper_snapshot()["decisions"]["managed"]["orphaned_local_pipeline_ids"]==["old"]
        assert stopped==[{k:service[k] for k in ("pid","start_ticks","port","checkpoint")}]


def test_process_inventory_honors_descendant_session_and_ignores_zombie(tmp_path):
    proc=tmp_path/"proc"
    for pid,state,sid in (("self","S",100),("119","S",100),("777","R",4000),("778","Z",5000)):
        (proc/pid).mkdir(parents=True)
        (proc/pid/"stat").write_text(f"777 (runner) {state} 1 4000 {sid} 0 0")
    assert EvaluationPipeline._live_local_sessions(proc)=={100,4000}


@pytest.mark.parametrize("stage,attempted,expect_stop", [
    ("queued", None, True), ("starting", None, True), ("loading", None, True),
    ("initializing", False, True), ("initializing", True, False),
    ("initializing", None, False),
])
def test_interrupted_pipeline_releases_only_before_dispatch(tmp_path, stage, attempted, expect_stop):
    pipe = build(tmp_path, Policy(), Evaluation())
    service = dict(pid=101, start_ticks=201, host="a100", port=5580,
                   state="ready", lifecycle="temporary", created_epoch=100,
                   checkpoint="/run", evaluation_owned=True)
    class Manager:
        def __init__(self):
            self.stopped = []
        def snapshot(self):
            return dict(jobs=[service])
        def stop(self, identity):
            self.stopped.append(identity)
            service["state"] = "stopping"
    manager = Manager()
    pipe.inference_for = lambda *_: manager
    row = dict(id="interrupted", benchmark="b1k2026", state="interrupted",
               stage=stage, service=dict(service, owned=True),
               request=dict(inference_device="a100", inference={},
                            evaluation=dict(policy_host="a100", policy_port=5580)))
    if attempted is not None:
        row["evaluation_start_attempted"] = attempted
    pipe.records[row["id"]] = row
    pipe.reap_native_services(lambda: [])
    pipe.reap_managed_services(lambda: manager, lambda: [], lambda: [], now=1000)
    assert len(manager.stopped) == int(expect_stop)
    pipe.reap_native_services(lambda: [])
    pipe.reap_managed_services(lambda: manager, lambda: [], lambda: [], now=1000)
    assert len(manager.stopped) == int(expect_stop)


def test_loading_orphan_timeout_protects_active_consumer_and_persistent(tmp_path):
    pipe = build(tmp_path, Policy(), Evaluation())
    pipe.timeout = 1800
    rows = [dict(pid=101, start_ticks=201, host="a100", port=5580,
                 checkpoint="/run", state="loading", lifecycle="temporary", created_epoch=100),
            dict(pid=102, start_ticks=202, host="a100", port=5581,
                 checkpoint="/manual", state="loading", lifecycle="persistent", created_epoch=100),
            dict(pid=103, start_ticks=203, host="a100", port=5582,
                 checkpoint="/unknown-age", state="loading", lifecycle="temporary")]
    class Manager:
        def __init__(self):
            self.stopped = []
        def snapshot(self):
            return dict(jobs=rows)
        def stop(self, identity):
            self.stopped.append(identity)
            next(r for r in rows if r["pid"] == identity["pid"])["state"] = "stopping"
    manager = Manager()
    reap = lambda now, consumers: pipe.reap_managed_services(lambda: manager, lambda: consumers, lambda: [], now=now)
    reap(1899, [])
    assert not manager.stopped
    evaluation = dict(id="live", state="running", kind="b1k2026_websocket", policy_identity=dict(rows[0]))
    reap(1900, [evaluation])
    assert not manager.stopped
    reap(1900, [])
    reap(2000, [])
    assert manager.stopped == [dict(pid=101, start_ticks=201, port=5580, checkpoint="/run")]


def test_dispatch_boundary_is_durable_before_native_start(tmp_path):
    class RecordingEvaluation(Evaluation):
        def prepare(self, req):
            saved = json.loads((tmp_path / (request()["id"] + ".json")).read_text())
            assert saved["evaluation_start_attempted"] is False
        def start(self, req):
            saved = json.loads((tmp_path / (request()["id"] + ".json")).read_text())
            assert saved["evaluation_start_attempted"] is True
            return super().start(req)
    pipe = build(tmp_path, Policy(), RecordingEvaluation())
    pipe.submit(request())
    assert finished(pipe)["state"] == "submitted"


@pytest.mark.parametrize("case,expected", [
    ("no_consumers", "stop_requested"), ("queued_same_weight", "queued_checkpoint"),
    ("other_weight", "stop_requested"), ("failed_plan", "stop_requested"),
    ("newly_queued", "queued_checkpoint"), ("excluded_port", "stop_requested"),
    ("live_eval", "evaluation_consumer"), ("no_trace", "pipeline_consumer"),
    ("other_popen", "pipeline_consumer"), ("remote", "pipeline_consumer"),
    ("receipt_unknown", "pipeline_consumer"), ("another_errno", "pipeline_consumer"),
])
def test_exec_rejected_before_worker_does_not_keep_temp_policy_forever(tmp_path, case, expected):
    pipe = build(tmp_path, Policy(), Evaluation())
    service = dict(pid=101, start_ticks=201, host="a100", port=5580, state="ready",
                   lifecycle="temporary", checkpoint="/v02/step020000/checkpoint",
                   checkpoint_sha256="same", created_epoch=10,
                   serve_spec=dict(training_identity=dict(run_id="run", optimizer_step=20000)))
    trace = ('  File "/repo/evaluation/scripts/groot_web_launch.py", line 847, in start\n'
             '    process = subprocess.Popen(prepared["argv"], cwd=self.root, stdin=subprocess.DEVNULL,\n'
             '  File "/usr/lib/python3.10/subprocess.py", line 1901, in _execute_child\n')
    row = dict(id="old", benchmark="b1k2026", state="failed", error_phase="evaluation_start",
               error_type="OSError", message="[Errno 7] Argument list too long: '/env/bin/python'",
               error_traceback=trace, request=dict(device="local", evaluation=dict(policy_host="a100", policy_port=5580)))
    if case == "no_trace":
        row.pop("error_traceback")
    elif case == "other_popen":
        row["error_traceback"] = trace.replace("groot_web_launch.py", "after_start.py")
    elif case == "remote":
        row["request"]["device"] = "a6000"
    elif case == "receipt_unknown":
        row["evaluation_id"] = "known-but-status-unknown"
    elif case == "another_errno":
        row["message"] = "[Errno 5] I/O error"
    pipe.records["old"] = row
    stopped = []
    manager = type("Manager", (), {"snapshot": lambda self: {"jobs": [service]},
                                   "stop": lambda self, identity: stopped.append(identity)})()
    active = [dict(id="running", state="running", policy_identity=service)] if case == "live_eval" else []
    plan = dict(run="run", items={"20000": dict(step=20000, state={"failed_plan": "failed", "newly_queued": "queued"}.get(case, "waiting_resources"),
                                    excluded_ports=[5580] if case == "excluded_port" else [],
                                    checkpoint_sha256="other" if case == "other_weight" else "same")})
    plans = [plan] if case in ("queued_same_weight", "failed_plan", "other_weight", "newly_queued", "excluded_port") else []
    pipe.reap_managed_services(lambda: manager, lambda: active, lambda: plans, now=1000)
    decision = pipe.reaper_snapshot()["decisions"]["managed"]
    assert decision["services"][0]["reason"] == expected
    assert ("old" in decision["confirmed_unstarted_pipeline_ids"]) == (case in
            {"live_eval", "no_consumers", "queued_same_weight", "failed_plan", "other_weight", "newly_queued", "excluded_port"})
    assert stopped == ([{k: service[k] for k in ("pid", "start_ticks", "port", "checkpoint")}]
                       if expected == "stop_requested" else [])
