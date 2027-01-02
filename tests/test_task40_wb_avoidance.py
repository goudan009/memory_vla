"""CPU geometry, actual Task40 client and official workbench/MCP submission paths."""
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np
import pytest

from benchmarks.b1k2026.evaluation import wb_avoidance as wb
from benchmarks.b1k2026.evaluation.recovery_controller import _log
from benchmarks.b1k2026.task40_controls import WB, K16, GRIPPER, controls, verify_service
from test_task40_full_controls import route  # real workbench fixture


@pytest.fixture(scope="module")
def model():
    return wb.WholeBodyModel(Path(__file__).resolve().parents[1]/"v2_1_preflight/robot_description/r1pro.urdf")


def pose(model, yaw=0.):
    return np.r_[.3,-.6,yaw,(model.lower+model.upper)/2]


def command(q):
    a = np.zeros(23)
    a[0], a[wb.ACT], a[14], a[22] = .5, q[3:], -.73, .87
    return a


def box_at(pt, i):
    lo = pt[i]+[wb.RADII[i]+.003,-.013,-.013]
    return wb.Boxes(lo[None,:],(lo+[.06,.026,.026])[None,:],np.array([False]))


def next_q(model,q,a):
    return model.integrate(q,np.r_[model.base_cap*a[:3]/30,a[wb.ACT]-q[3:]])


@pytest.mark.parametrize("yaw", [-1.73, .4, 2.10])
def test_every_control_point_and_both_tcp_jacobians(model,yaw):
    q = pose(model,yaw)
    q[3:] += .075*np.sin(np.arange(18)+yaw)
    p,r,j,e = model.geometry(q,jac=True)
    targets,rots,_ = model.fk(q)
    np.testing.assert_allclose(targets,p[wb.HANDS],atol=2e-12)
    np.testing.assert_allclose(rots,r,atol=2e-12)
    for col in range(21):
        d = np.eye(21)[col]*1e-6
        pp,rp = model.geometry(q+d)
        pm,rm = model.geometry(q-d)
        dp = (pp-pm)/2e-6
        assert np.max(abs(dp-j[:,:,col])) < 1e-5
        for arm,hand in enumerate(wb.HANDS):
            numeric = np.r_[dp[hand],_log(rp[arm]@rm[arm].T)/2e-6]
            assert np.max(abs(e[6*arm:6*arm+6,col]-numeric)) < 1e-5


def test_body_twist_mapping_at_nonzero_nominal_yaw(model):
    q = pose(model,.83)
    for omega in (0, 1e-7, -.02):
        d = np.r_[.013,-.008,omega,np.zeros(18)]
        diff = np.stack([(model.integrate(q,d+k)-model.integrate(q,d-k))[:3]/2e-7
                         for k in 1e-7*np.eye(21)[:3]],axis=1)
        np.testing.assert_allclose(wb.body_increment_map(q[2],d), diff, atol=1e-7)


@pytest.mark.parametrize("far", [False, True])
def test_exact_transparent_action_when_clear(model,far):
    q = pose(model,.91)
    a = command(q).astype("float32")
    boxes = wb.Boxes(np.ones((int(far),3))*4,np.ones((int(far),3))*5,np.zeros(int(far),bool))
    ctrl = wb.Avoidance(model)
    assert ctrl.correct(a,q,boxes) is a
    assert not ctrl.receipt()["intervened_ticks"]


@pytest.mark.parametrize("i", [0,wb.NAMES_CP.index("right_realsense_link")],
                         ids=["base-vs-oven-door","wrist-camera-vs-counter"])
def test_avoidance_accepts_feasible_improvement_preserving_both_eefs(model,i):
    q = pose(model)
    a = command(q)
    b = box_at(model.geometry(q)[0],i)
    nominal,r0 = model.geometry(next_q(model,q,a))
    original = wb.distances(nominal,b)[0]
    drift = []
    for weight in (25.,0.):
        ctrl = wb.Avoidance(model,eef_weight=weight)
        out = ctrl.correct(a,q,b)
        p,r = model.geometry(next_q(model,q,out))
        assert wb.distances(p,b)[0][i,0] > original[i,0]+1e-6
        assert np.all(out[[14,22]]==a[[14,22]])
        assert np.all(abs(out[:3])<=1)
        assert np.all(abs(out[wb.ACT]-q[3:]) <= ctrl.rated[3:]+1e-9)
        assert np.all((out[wb.ACT]>=model.lower) & (out[wb.ACT]<=model.upper))
        assert 0 < ctrl.receipt()["max_correction_rated"] <= wb.CORRECTION_CAP+1e-12
        drift.append(np.linalg.norm(p[wb.HANDS]-nominal[wb.HANDS])+np.linalg.norm(r-r0)*.2)
    assert drift[0] < .25*drift[1]


def test_speed_box_fallback_and_nonfinite_rejection(model,monkeypatch):
    q = pose(model)
    a = command(q)
    a[wb.ACT[1]] = model.upper[1]+1.
    b = box_at(model.geometry(q)[0],0)
    ctrl = wb.Avoidance(model)
    monkeypatch.setattr(wb,"solve",lambda *args:np.zeros(21))
    out = ctrl.correct(a,q,b)
    assert not ctrl.accepted and ctrl.bounded == 1
    assert np.all(abs(out[wb.ACT]-q[3:])<=ctrl.rated[3:]+1e-9)
    assert np.array_equal(out[[14,22]],a[[14,22]])
    a[0] = np.nan
    with pytest.raises(ValueError,match="finite"):
        ctrl.correct(a,q,b)


def test_penetration_normal_is_outward_even_inside_box():
    p = np.zeros((len(wb.SPHERES),3))+.2
    p[:,1] = .05
    b = wb.Boxes(np.array([[0.,0,0]]),np.array([[1.,1,1]]),np.array([False]))
    h,n = wb.distances(p,b)
    assert np.allclose(h[:,0],-.05-wb.RADII-wb.SAFE)
    assert np.all(n[:,0] == [0,-1,0])


def test_shell_exemption_is_per_gripper_per_target_not_wrist():
    p = np.zeros((len(wb.SPHERES),3))
    p[wb.HANDS[0],1] = .5
    b = wb.Boxes(np.zeros((2,3)),np.ones((2,3)),np.array([True,False]))
    h,_ = wb.distances(p,b)
    assert np.isfinite(h).all()
    for kwargs in (dict(placing=(False,True)),dict(button=p[wb.HANDS[1]])):
        h,_ = wb.distances(p,b,**kwargs)
        inf = np.zeros_like(h,dtype=bool)
        inf[wb.HANDS[1],0] = True
        assert np.array_equal(np.isinf(h),inf)


class Link:
    def __init__(self,path,lo):
        self.prim_path = path
        self.lo = np.array(lo,dtype=float)
        self.reads = 0

    @property
    def aabb(self):
        self.reads += 1
        return self.lo, self.lo+.05


def obj(name,link_names=("base_link",),*,fixed=True,n=0,lo=(0,0,.1),category="furniture"):
    links = {s:Link("/World/scene/"+name+"/"+s,lo) for s in link_names}
    return NS(name=name,category=category,links=links,root_link=next(iter(links.values())),
              fixed_base=fixed,n_dof=n)


def test_registered_local_scene_filter_cache_and_moving_link_refresh():
    bag = obj("popcorn_bag_73")
    micro = obj("microwave_hjjxmi_0",("base_link","link_0"),n=1)
    oven = obj("oven_ffitak_0",("base_link","door"),n=1)
    lamp = obj("floor_lamp_1")
    far = obj("stool",fixed=False,lo=(3,0,0))
    robot = obj("unknown_native_robot")
    robot.scene = NS(objects=[robot,bag,micro,oven,lamp,far,obj("floors_0"),obj("custom",category="floors"),
                              obj("controllable__r1pro_0"),obj("robot_r1_0")])
    geom = wb.LocalGeometry(robot,dict(bag=bag,microwave=micro))
    local = geom.nearby(np.zeros(3))
    assert len(local)==4 and sum(local.shell)==1
    assert lamp.root_link.reads==1 and not bag.root_link.reads and not micro.links["link_0"].reads
    oven.links["door"].lo = np.array([5,4,1])
    far.root_link.lo = np.zeros(3)
    assert len(geom.nearby(np.zeros(3)))==4
    assert lamp.root_link.reads==1 and oven.links["door"].reads==3 and far.root_link.reads==3
    assert len(geom.nearby(np.array([5,4,1])))==1


@pytest.mark.parametrize("mode", [True, None, "V1", ""])
def test_invalid_modes_cannot_start(mode):
    from workbench.mcp.job_control import _request_config
    from workbench.mcp.workbench_client import WorkbenchError
    with pytest.raises(WorkbenchError):
        _request_config("evaluation",{WB:mode})


@pytest.mark.parametrize("use_k16",[False, True])
def test_formal_evaluator_cli_preview_and_unchanged_service_identity(route,use_k16):
    from benchmarks.b1k2026.evaluation.evaluator import parse_wrapper_args
    from benchmarks.b1k2026.evaluation.runner import evaluator_command
    from workbench.mcp.job_control import _request_config, _preview_digest
    from workbench.mcp.workbench_client import WorkbenchError
    mgr,inf,ireq,req = route
    with pytest.raises(WorkbenchError):
        _request_config("inference",ireq|{WB:"v1"})
    spec = inf.prepare(ireq|{K16:use_k16},check_port=False)["serve_spec"]
    assert WB not in spec
    mgr.policy_resolver=lambda *a:dict(spec,pid=42,start_ticks="123",state="ready",serve_spec=spec)
    req |= {K16:use_k16}
    legacy = mgr.prepare(req)["plan"]
    assert mgr.prepare(req|{WB:"off"})["plan"] == legacy
    plan = mgr.prepare(req|{WB:"v1"})["plan"]
    selected = controls(req|{WB:"v1"})
    assert plan["task40_controls"] == selected
    cfg = _request_config("evaluation",req|{WB:"v1"})
    assert _preview_digest("evaluation",cfg,dict(plan=plan))
    parsed,_ = parse_wrapper_args(evaluator_command(plan["evaluator"])[2:])
    assert controls(vars(parsed)) == selected
    assert plan["policy_identity"] == legacy["policy_identity"]
    assert WB not in plan["policy_identity"]
    with pytest.raises(ValueError):
        verify_service(spec,controls({K16:not use_k16,WB:"v1"}))
    for overrides in (dict(stage_selection=dict(execution="independent")),dict(device="a6000")):
        with pytest.raises(WorkbenchError):
            _request_config("evaluation",cfg|overrides)


def test_receipt_provenance_and_missing_are_not_zero(tmp_path):
    from benchmarks.b1k2026.evaluation.wb_receipts import episode_receipts
    cfg=controls({K16:True,WB:"v1"})
    key="env02/json/make_microwave_popcorn_303_1.json"
    p=tmp_path/"env02/task40_control_receipts/303_r1.json"
    m=dict(instance_id=303,rollout_id=1,steps=5)
    read=lambda:episode_receipts(tmp_path,[key],[m],cfg)[0]
    assert read()["status"]=="unknown"
    p.parent.mkdir(parents=True)
    r=dict(wb_avoidance_mode="v1",task40_controls=cfg,complete=True,total_ticks=5,
           native_applied_count=5,ack_count=5,accepted_ticks=1,intervened_ticks=2,
           mean_elapsed_ms=1.,max_correction_rated=.2,top_triggered_links={"base_link":2},
           obstacle_count=8,rate_limited_nominal_ticks=0)
    p.write_text(json.dumps(r))
    assert read()["status"]=="recorded" and read()["total_ticks"]==5
    p.write_text(json.dumps(r|dict(ack_count=4)))
    assert read()["status"]=="unknown"


def test_cpu_active_path_and_cached_query_budget(model):
    q=pose(model); a=command(q); b=box_at(model.geometry(q)[0],0)
    ctrl=wb.Avoidance(model)
    robot=obj("r"); micro=obj("microwave"); bag=obj("bag")
    robot.scene=NS(objects=[bag,micro]+[obj(str(i),fixed=(i>=3),lo=(i*.16,0,.1)) for i in range(160)])
    catalog=wb.LocalGeometry(robot,dict(bag=bag,microwave=micro))
    for _ in range(12):
        ctrl.correct(a,q,b)
    start=perf_counter()
    for _ in range(120):
        ctrl.correct(a,q,b)
    active=(perf_counter()-start)*1000/120
    start=perf_counter()
    for _ in range(240):
        catalog.nearby(q[:3])
    query=(perf_counter()-start)*1000/240
    print(f"CPU active tick {active:.3f} ms; 161-box query (3 moving) {query:.3f} ms")
    assert ctrl.accepted==132 and active<3. and query<.5


@pytest.mark.parametrize("k16,mode",[(True,"off"), (False,"v1"), (True,"v1")])
def test_two_native_rollouts_apply_actual_controller_and_reset_receipts(model, tmp_path, monkeypatch, k16, mode):
    """Real configure_recording -> (optional ACK) -> physics boundary, twice.
    Only external simulator objects and the socket transport are fixtures.
    """
    import msgpack
    import sys
    import torch
    from benchmarks.b1k2026.evaluation.evaluator import configure_recording
    from benchmarks.b1k2026.inference.stage_chunk_ack import StageChunkAck
    q = pose(model)
    original = torch.tensor(command(q),dtype=torch.float32)
    robot = obj("controllable__r1pro_0")
    names = list(wb.NAMES)+[str(i) for i in range(10)]
    robot.joint_names = names
    robot.get_joint_positions = lambda:np.r_[q[3:],np.zeros(10)]
    robot.get_position_orientation = lambda:(np.r_[q[:2],0.], [0,0,0,1])
    near = obj("oven_ffitak_0", lo=box_at(model.geometry(q)[0],0).lo[0])
    micro,bag = obj("microwave_hjjxmi_0",lo=(7,0,0)),obj("popcorn_bag_73")
    robot.scene = NS(objects=[robot,near,micro,bag])
    accessor = NS(robot=robot,shared_env=NS(task=NS(activity_name="make_microwave_popcorn")),
                  object_scope={"microwave.n.02_1":micro,"popcorn__bag.n.01_1":bag})
    monkeypatch.setitem(sys.modules,"omnigibson", NS(sim=NS(get_sim_step_dt=lambda:1/30)))
    # Use the identical SHA-verified copy checked into the repository.
    monkeypatch.setattr(wb,"WholeBodyModel",lambda:model)
    wire = controls({K16:k16})
    ack = StageChunkAck(16,full_controls=wire)
    physical = []
    class Socket:
        packets = []
        def recv(self): return self.packets.pop(0)
        def send(self,data):
            assert len(physical) == ack.tick+1
            commit = ack.commit(msgpack.unpackb(data)["stage_chunk_applied"])
            self.packets.append(msgpack.packb(dict(stage_chunk_committed=commit)))

    class Client:
        _ws = Socket()
        _packer = NS(pack=msgpack.packb)
        _server_metadata = dict(stage_chunk_ack_required=True,execution_steps=16,task40_controls=wire)
        def act(self,obs):
            ack.require_observation(obs)
            ack.prepare((len(physical)%3),lambda:None)
            ack.capture(original)
            self._ws.socket.packets.append(msgpack.packb(dict(action=original.tolist(),stage_chunk=ack.pending)))
            ack.sent = True
            self._ws.recv()
            return original.clone()

    class Native:
        policy = NS(policy=Client(),reset=ack.reset,forward=lambda obs:original.clone())
        instance_eval_states = [NS(env_accessor=accessor)]
        def load_batch(self,*args): pass
        def _write_video(self,state): pass
        def _apply_actions(self,actions,active_env_indices):
            physical.append(actions[0].clone())
        def run(self, instances, **kwargs):
            self.policy.reset()
            for _ in range(3):
                self._apply_actions(self.policy.forward({}).unsqueeze(0),[0])
                self._workbench_action_steps[0]=self._workbench_action_steps.get(0,0)+1

    monkeypatch.setattr(sys.modules[__name__],"unpackb",msgpack.unpackb,raising=False)
    selected=controls({K16:k16,WB:mode})
    ids=tuple(range(301,311))
    configure_recording(Native,steps_per_frame=1,seed=41,seed_stride=1,seed_everything=lambda _:None,
                        output=tmp_path,public_task40_ids=ids,full_controls=selected)
    env=Native()
    for rollout in range(2):
        env.run([301],rollout_id=rollout)
        [file]=list((tmp_path/"task40_control_receipts").glob(f"*_r{rollout}.json"))
        receipt=json.loads(file.read_text())
        assert receipt["complete"] and receipt["native_applied_count"]==3
        assert receipt["ack_count"]==(3 if k16 else None)
        if mode=="off":
            assert "wb_avoidance_mode" not in receipt and torch.equal(physical[-1],original)
        else:
            assert receipt["wb_avoidance_mode"]=="v1"
            assert receipt["total_ticks"]==receipt["accepted_ticks"]==3
            assert receipt["mean_elapsed_ms"]>0
            assert any("oven_ffitak_0/base_link" in k for k in receipt["top_triggered_pairs"])
            assert not torch.equal(physical[-1],original)
            assert torch.equal(physical[-1][[14,22]],original[[14,22]])
        if k16:
            rows=[json.loads(line) for line in (tmp_path/"task40_control_applied"/
                        (file.stem+".jsonl")).read_text().splitlines()]
            assert all(r["a_final"]==original.tolist() and r["a_applied"]==a.tolist()
                       for r,a in zip(rows,physical[-3:]))


@pytest.mark.parametrize("trial", ["nonfinite","towards-wall"])
def test_rejected_solver_candidate_sends_exact_feasible_nominal(model,monkeypatch,trial):
    q=pose(model)
    a=command(q)
    dx=np.zeros(21)
    dx[0] = np.nan if trial=="nonfinite" else .25
    monkeypatch.setattr(wb,"solve",lambda *args:dx)
    ctrl=wb.Avoidance(model)
    assert ctrl.correct(a,q,box_at(model.geometry(q)[0],0)) is a
    assert ctrl.active==1 and ctrl.accepted==0


def test_no_silent_missing_microwave_and_offsite_client_rejected():
    from benchmarks.b1k2026.evaluation.a6000_workbench import A6000NativeEvaluationManager
    bag=obj("current_bag")
    robot=obj("r")
    micro=obj("m",("link_0",))
    robot.scene=NS(objects=[bag,micro])
    with pytest.raises(ValueError,match="base_link"):
        wb.LocalGeometry(robot,dict(bag=bag,microwave=micro))
    with pytest.raises(ValueError,match="4090"):
        A6000NativeEvaluationManager.prepare(None,{WB:"v1"})


def test_solver_time_and_box_bounds():
    rng=np.random.default_rng(581)
    e=rng.normal(0,.025,(12,21))
    n=rng.normal(0,.016,(16,21))
    deficit=rng.normal(.002,.003,16)
    lo,hi=np.full(21,-.45),np.full(21,.45)
    for _ in range(8):
        wb.solve(e,n,deficit,lo,hi)
    start=perf_counter()
    for _ in range(120):
        out=wb.solve(e,n,deficit,lo,hi)
    elapsed=(perf_counter()-start)*1000/120
    print(f"32-step convex solver {elapsed:.3f} ms")
    assert elapsed < 2. and np.all((out>=lo) & (out<=hi))
