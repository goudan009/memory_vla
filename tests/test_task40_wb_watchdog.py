"""Real evaluator instrumentation -> worker file -> workbench outbox -> mock transport."""
import json
import signal
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from benchmarks.b1k2026.evaluation import wb_watchdog as wd
from benchmarks.b1k2026.task40_controls import controls, WB
from workbench import notifications as notify


def make_worker(root, name="env01", job="job_187"):
    root.mkdir(exist_ok=True,parents=True)
    (root/"job.json").write_text(json.dumps({"job_id":job}))
    worker=root/name
    worker.mkdir(exist_ok=True)
    return worker


def sample(t=300, **kw):
    return dict(dict(total_ticks=t,intervened_ticks=t,accepted_ticks=1,mean_elapsed_ms=25.,
                     geometry_query_ms=19.,solver_ms=3.,max_correction_rated=.45,
                     top_triggered_pairs={"base × /oven":t,"arm × /bar":20,"wrist × /wall":15,
                                          "other × /door":8},top_triggered_links={"base":t},
                     obstacle_count=8,wb_avoidance_mode="v1"),**kw)


def test_four_rules_across_repeated_checks_and_new_rollouts(tmp_path,capsys):
    output=make_worker(tmp_path)
    w=wd.RuntimeWatchdog(output,"301_r0")
    w.checkpoint(sample())
    for i,avg in enumerate([500.,250.,500.,500.],1):
        w.native_window(128*i,w.window_end+.128*avg)
        if i < 4: assert "step_slow" not in w.seen
    w.checkpoint(sample())
    assert w.seen==wd.RULES
    rows=list(wd.read_alerts(w.path))
    assert len(rows)==4 and all((r["job_id"],r["env"])==("job_187","env01") for r in rows)
    assert rows[-1]["tick"]==512 and rows[-1]["metrics"]["previous_window_ms"]==500.
    assert len(rows[1]["metrics"]["top_triggered_pairs"])==3
    assert capsys.readouterr().out.count("B1K_RUNTIME_ALERT ")==4
    restart=wd.RuntimeWatchdog(output,"302_r1")
    restart.checkpoint(sample())
    assert len(list(wd.read_alerts(w.path)))==4


def test_strict_thresholds_two_windows_and_first_300_only(tmp_path,monkeypatch):
    w=wd.RuntimeWatchdog(make_worker(tmp_path),"301_r0")
    w.checkpoint(sample(mean_elapsed_ms=20.,geometry_query_ms=15.,intervened_ticks=240,
                        top_triggered_pairs={"base × rug":210}))
    w.checkpoint(sample(500,mean_elapsed_ms=1.,geometry_query_ms=.5))
    for i in range(2): w.native_window((i+1)*128,(i+1)*57.59)
    assert not w.path.exists()
    w.checkpoint(sample(500,mean_elapsed_ms=18.,geometry_query_ms=16.))
    assert w.seen=={"wb_slow_tick"}
    monkeypatch.setenv("B1K_WB_ALERT_GEOMETRY_QUERY_MS","30")
    w2=wd.RuntimeWatchdog(make_worker(tmp_path,"env02"),"302_r0")
    w2.checkpoint(sample(500,mean_elapsed_ms=18.,geometry_query_ms=16.))
    assert not w2.path.exists()
    monkeypatch.setenv("B1K_WB_ALERT_PAIR_RATE","1.5")
    with pytest.raises(ValueError): wd.thresholds()


@pytest.mark.parametrize("termination",["success","exception","sigterm"])
def test_native_evaluator_partial_checkpoint_abort_and_cleanup(tmp_path,monkeypatch,termination):
    from benchmarks.b1k2026.evaluation import evaluator as ev
    from benchmarks.b1k2026.evaluation.performance import RolloutPerformance
    output=make_worker(tmp_path)
    partial=output/"task40_control_receipts/301_r0.partial.json"
    checked=[]
    clock=[0.]
    monkeypatch.setattr(ev,"RolloutPerformance",lambda:RolloutPerformance(clock=lambda:clock[0]))
    pub=Mock();pub.requested.return_value=False
    monkeypatch.setattr(ev,"PreviewPublisher",lambda *a,**kw:pub)
    class Native:
        policy=NS()
        instance_eval_states=[NS(instance_id=301,metrics=[],obs={"task_id":NS(item=lambda:40)})]
        def load_batch(self,*a): pass
        def _write_video(self,*a): pass
        def _step_fn(self,active):
            clock[0]+=.5
        def run(self,ids,**kw):
            self._wb_controller=NS(receipt=lambda:sample(self.i))
            for self.i in range(1,1014):
                self._step_fn([0])
                if self.i<300: assert not partial.exists()
                if self.i in (300,500,1000):
                    data=json.loads(partial.read_text())
                    assert data["total_ticks"]==self.i and not data["complete"]
                    assert set(sample())<=data.keys()
                    checked.append(self.i)
            if termination=="exception": raise ValueError("sim stopped")
            if termination=="sigterm":
                signal.raise_signal(signal.SIGTERM)
    old_term=signal.getsignal(signal.SIGTERM)
    selected=controls({WB:"v1"})
    ev.configure_recording(Native,steps_per_frame=1,seed=1,seed_stride=1,seed_everything=lambda _:None,
                           output=output,public_task40_ids=tuple(range(301,311)),full_controls=selected)
    if termination=="success":
        Native().run([301])
        final=json.loads(partial.with_name("301_r0.json").read_text())
        assert final["complete"] and final["total_ticks"]==final["native_applied_count"]==1013
        assert not partial.exists()
    else:
        with pytest.raises(ValueError if termination=="exception" else SystemExit):
            Native().run([301])
        current=json.loads(partial.read_text())
        assert current["total_ticks"]==1013 and current["complete"] is False
        assert not partial.with_name("301_r0.json").exists()
    assert signal.getsignal(signal.SIGTERM)==old_term
    assert checked==[300,500,1000]
    records=list(wd.read_alerts(output/wd.ALERT_FILE))
    assert {r["rule"] for r in records}==wd.RULES and len(records)==4


def test_notifications_route_same_state_dedup_isolation_and_optout(tmp_path,monkeypatch):
    project=tmp_path/"Output/B1k2026"
    monkeypatch.setattr(notify,"ANOMALY_ROOT",project)
    root=project/"v0/v00/train012/step020000/eval/task040/eval038"
    output=make_worker(root)
    delivered=[]
    center=notify.NotificationCenter(tmp_path/"config", transport=lambda c,m,t:delivered.append(notify.payload(c,m,t)))
    center.configure({"enabled":True,"url":"https://open.feishu.cn/open-apis/bot/v2/hook/unit-test"})
    assert "evaluation_anomaly" in center.public()["events"]
    src="b1k2026:evaluation:local"
    row=dict(id="job_187",state="running",task40_controls=controls({WB:"v1"}),output=str(root),
             display_evaluation_name="Eval038")
    center.observe(src,"evaluation",[row]) # live baseline already observed
    w=wd.RuntimeWatchdog(output,"301_r0"); w.checkpoint(sample())
    for other in [dict(row,id="wrong"),dict(row,device="a6000"),dict(row,task40_controls={})]:
        center.observe(src,"evaluation",[other])
    assert not any(e["event"]=="evaluation_anomaly" for e in center.public()["history"])
    center.observe(src,"evaluation",[row])
    center.observe(src,"evaluation",[row])
    assert sum(e["event"]=="evaluation_anomaly" for e in center.public()["history"])==3
    w2=wd.RuntimeWatchdog(make_worker(root,"env02"),"302_r0");w2.checkpoint(sample())
    center.observe(src,"evaluation",[row])
    assert sum(e["event"]=="evaluation_anomaly" for e in center.public()["history"])==6
    for _ in range(8): center.deliver()
    cards=[x["card"] for x in delivered if x["card"]["header"]["template"]=="red"]
    assert len(cards)==6
    content=json.dumps(cards,ensure_ascii=False)
    for term in ("Eval038","job_187","env01","env02","25.0 ms","100.0%","base × /oven","wb_dominant_pair"):
        assert term in content
    center.configure({"events":["evaluation_start"]})
    assert "evaluation_anomaly" not in center.public()["events"]
    w.native_window(128,65.);w.native_window(256,130.)
    center.observe(src,"evaluation",[row])
    assert sum(e["event"]=="evaluation_anomaly" for e in center.public()["history"])==6


def test_blas_limit_only_in_selected_evaluator_environment():
    from benchmarks.b1k2026.evaluation.runner import configure_wb_blas
    template=dict(OPENBLAS_NUM_THREADS="32",OMP_NUM_THREADS="7")
    for selected in (None,{"task40_k16_ack":True},{WB:"off"}):
        baseline=template.copy()
        configure_wb_blas(baseline, selected)
        assert baseline==template
    client=template.copy();configure_wb_blas(client,controls({WB:"v1"}))
    assert client==dict(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",BLIS_NUM_THREADS="1",OMP_NUM_THREADS="7")


def test_existing_eval_subscription_defaults_on_then_remembers_opt_out(tmp_path):
    from contextlib import closing
    center=notify.NotificationCenter(tmp_path,transport=lambda *args:None)
    old={"enabled":True,"provider":"feishu","events":["evaluation_start"],"secret":"","url":""}
    with closing(center._db()) as db, db:
        db.execute("INSERT INTO config VALUES(1,?)",(json.dumps(old),))
    assert center.public()["events"]==["evaluation_start","evaluation_anomaly"]
    center.configure({"enabled":False,"events":["evaluation_start"]})
    assert notify.NotificationCenter(tmp_path).public()["events"]==["evaluation_start"]
