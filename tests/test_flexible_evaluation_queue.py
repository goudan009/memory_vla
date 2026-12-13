import copy
import threading
from types import SimpleNamespace
from workbench.jobs.auto_evaluation import AutoEvaluation, eligible_items
from workbench.experiments.evaluation_ledger import coverage


def make(tmp_path):
    a=AutoEvaluation(tmp_path, SimpleNamespace(snapshot=lambda _:[]), None, threading.RLock())
    for n in ("a","b"):
        a.plans[n]=dict(id=n,run=n,created_at=1 if n=="a" else 2,config=dict(episodes=10,scope="full"),items={
            "10000":dict(step=10000,state="waiting_resources"),
            "20000":dict(step=20000,state="waiting_checkpoint")})
        a._save(a.plans[n])
    return a


def test_queue_priority_hold_persistence(tmp_path):
    a=make(tmp_path)
    original=copy.deepcopy(a.plans["b"]["config"])
    a.queue_control("b",20000,"promote")
    assert [(p["id"],s) for p,s in eligible_items(a.snapshot()["plans"])][0]==("b","20000")
    a.queue_control("b",20000,"hold")
    assert ("b","20000") not in [(p["id"],s) for p,s in eligible_items(a.snapshot()["plans"])]
    assert a.protected("b")
    b=AutoEvaluation(tmp_path,a.pipeline,None,threading.RLock())
    assert b.plans["b"]["items"]["20000"]["state"]=="held"
    assert b.plans["b"]["config"]==original
    b.queue_control("b",20000,"release")
    assert [(p["id"],s) for p,s in eligible_items(b.snapshot()["plans"])][0]==("b","20000")
    row=next(x for x in coverage([],b.snapshot()["plans"]) if x["run"]=="b" and x["step"]==20000)
    assert row["priority"]>0 and row["queue_state"]=="waiting_checkpoint"


def test_submitted_or_terminal_cannot_be_requeued(tmp_path):
    import pytest
    a=make(tmp_path)
    a.plans["a"]["items"]["10000"].update(state="evaluating",pipeline_id="p",evaluation_id="e")
    a.plans["a"]["items"]["20000"].update(state="complete")
    for step in (10000,20000):
        for action in ("promote","hold","release"):
            with pytest.raises(ValueError):
                a.queue_control("a",step,action)
    assert all(p["id"]!="a" for p,s in eligible_items(a.snapshot()["plans"]))


def test_independent_items_no_head_of_line_blocking(tmp_path):
    a=make(tmp_path)
    a.plans["a"]["items"]["10000"].update(state="evaluating",pipeline_id="p")
    a.plans["b"]["items"]["10000"].update(state="held")
    assert [(p["id"],s) for p,s in eligible_items(a.snapshot()["plans"])]==[("a","20000"),("b","20000")]


def test_native_pause_and_queued_resume(tmp_path,monkeypatch):
    from contextlib import nullcontext
    from workbench.jobs import auto_evaluation as module
    a=make(tmp_path)
    row=dict(id="e",state="running",management={"pause":True},folder="Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval001",stage_protocol="diagnostic-stage-v1",gpus=[0])
    calls=[]
    def pause(req):
        calls.append(("pause",req))
        row["state"]="paused"
        return {"state":"stopping"}
    def prepare(req):
        calls.append(("prepare",req))
        return {"plan":{"resume_job_id":"e"}}
    def start(req):
        calls.append(("start",req))
        return {"id":"e"}
    a.adapter=SimpleNamespace(evaluation=SimpleNamespace(snapshot_native=lambda **kw:[row],pause=pause,prepare=prepare,start=start))
    a.plans["a"]["items"]["10000"].update(state="evaluating",pipeline_id="p",evaluation_id="e")
    a.queue_control("a",10000,"pause")
    assert a.plans["a"]["items"]["10000"]["state"]=="pause_requested"
    a.queue_control("a",10000,"resume")
    assert a.plans["a"]["items"]["10000"]["state"]=="resume_queued"
    assert calls==[("pause",{"run":row["folder"],"benchmark":"b1k2026"})]
    assert not a._resume_queued(a.plans["a"],"10000",[row,dict(state="running",gpus=[0])],{})
    monkeypatch.setattr(module,"maintenance_guard",lambda *_:nullcontext())
    assert a._resume_queued(a.plans["a"],"10000",[row],{})
    assert a.plans["a"]["items"]["10000"]["state"]=="evaluating"
    assert [x[0] for x in calls]==["pause","prepare","start"]
    assert calls[-1][1]["resume_from"]==row["folder"]
