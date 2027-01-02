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
        self.reads = self.pose_reads = 0
        self.quat = np.array([0.,0.,0.,1.])

    def get_position_orientation(self):
        self.pose_reads += 1
        return self.lo, self.quat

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
    # Teleports during the two cached ticks become visible on the 10 Hz refresh.
    for _ in range(2):
        assert set(geom.nearby(np.zeros(3)).paths)==set(local.paths)
    refreshed=geom.nearby(np.zeros(3))
    assert far.root_link.prim_path in refreshed.paths and oven.links["door"].prim_path not in refreshed.paths
    assert lamp.root_link.reads==1
    assert oven.links["door"].reads==far.root_link.reads==1
    assert oven.links["door"].pose_reads==far.root_link.pose_reads==2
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
    assert "geometry_query_ms" not in read()  # historical receipts: missing is not zero
    p.write_text(json.dumps(r|dict(geometry_query_ms=.12,solver_ms=.38)))
    assert read()["geometry_query_ms"]==.12 and read()["solver_ms"]==.38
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
            assert receipt["geometry_query_ms"]>0 and receipt["solver_ms"]>0
            assert receipt["mean_elapsed_ms"]>=receipt["geometry_query_ms"]+receipt["solver_ms"]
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
    print(f"48-step convex solver {elapsed:.3f} ms")
    assert elapsed < 1.5 and np.all((out>=lo) & (out<=hi))


# The lawn, paver, microwave and bar prim paths are from eval036 / issue #185.
# Additional adversarial names and controlled CPU bounds exercise boundaries;
# this is not a replay of Isaac trajectories or a measurement of PhysX timing.
class SceneLink(Link):
    def __init__(self, owner, key, lo, hi):
        super().__init__(f"/World/scene_0/{owner}/{key}",lo)
        self.hi=np.array(hi,dtype=float)

    @property
    def aabb(self):
        self.reads+=1
        return self.lo,self.hi


def scene_object(name, bounds, *, category="furniture", fixed=True, dofs=0):
    links={key:SceneLink(name,key,*pair) for key,pair in bounds.items()}
    return NS(name=name,category=category,fixed_base=fixed,n_dof=dofs,links=links,
              root_link=links["base_link"])


@pytest.fixture
def kitchen(model):
    q=pose(model)
    micro_name="articulated__microwave_hjjxmi_0"
    distant=([8,7,.8],[8.6,7.6,1.2])
    micro=scene_object(micro_name,dict.fromkeys(
        ["base_link","link_0","glass","handle","meta__base_link_togglebutton_0_0_link"],distant),dofs=1)
    bag=scene_object("popcorn_bag_73",{"base_link":distant})
    robot=obj("controllable__r1pro_0")
    robot.get_position_orientation=lambda:(np.r_[q[:2],0.],[0,0,0,1])
    robot.get_joint_positions=lambda:np.r_[q[3:],np.zeros(10)]
    layers=[scene_object(name,{"base_link":([-9,-7,-.03],[9,7,top])},category=cat)
            for name,cat,top in [("lawn_aztwla_0","lawn",.01),("paver_sekqqq_0","paver",.02),
                                 ("unclassified_ground_0","other",.06)]]
    def build(*extras,bar=None):
        robot.scene=NS(objects=[robot,micro,bag,*layers,*extras])
        acc=NS(robot=robot,shared_env=NS(task=NS(activity_name="make_microwave_popcorn")),
               object_scope={"microwave.n.02_1":micro,"popcorn__bag.n.01_1":bag,"countertop.n.01_1":bar})
        ctrl=wb.Avoidance(model)
        ctrl.indices=list(range(18))
        ctrl.scene=wb.LocalGeometry(robot,wb.task40_scope_objects(acc))
        return ctrl,acc
    return NS(q=q,build=build,bag=bag,micro=micro,layers=layers)


def test_eval036_open_space_filters_ground_glass_and_nonphysical_marker_paths(kitchen):
    span=([-5,-5,-1],[5,5,2])
    extras=scene_object("oven_ffitak_0",{"base_link":([8,7,1],[9,8,2]),
        "meta__heatsource_0":span,"hidden_alias":span,"by_name":span,
        "metal_meta__guard":([8,7,1],[9,8,2]),"noncolliding_visual":span})
    extras.links["hidden_alias"].prim_path="/World/scene_0/oven_ffitak_0/meta__inside_0/link"
    extras.links["by_name"].name="meta__hotspot"
    extras.links["noncolliding_visual"].visual_only=True
    more=[scene_object(f"{category}_surface",{"base_link":span},category=category)
          for category in ("floors","driveway","rug","carpet")]
    ctrl,acc=kitchen.build(extras,*more)
    geom=ctrl.scene
    assert set(geom.paths)=={kitchen.micro.root_link.prim_path,extras.root_link.prim_path,
                             extras.links["metal_meta__guard"].prim_path}
    assert geom.paths[geom.shell].tolist()==[kitchen.micro.root_link.prim_path]
    assert not any(l.reads for k,l in kitchen.micro.links.items() if k!="base_link")
    assert not any(l.reads for k,l in extras.links.items() if k not in ("base_link","metal_meta__guard"))
    a=command(kitchen.q)
    for _ in range(6):
        assert ctrl.step(a,acc) is a
    receipt=ctrl.receipt()
    assert receipt["total_ticks"]==6 and receipt["intervened_ticks"]==0


def test_eval036_nearby_dynamic_aabbs_refresh_only_inside_halo(kitchen):
    span=lambda x:([x,0,.1],[x+.2,.2,.5])
    near=scene_object("oven_ffitak_0",{"base_link":span(1),"oven_door":span(1)},dofs=1)
    far=[scene_object(f"drawer_{i}",{"base_link":span(8+i)},fixed=False) for i in range(80)]
    geom=kitchen.build(near,*far)[0].scene
    door=near.links["oven_door"]
    for _ in range(30):
        geom.nearby(np.zeros(3))
    assert all(o.root_link.reads==1 for o in far)  # registration only
    assert near.root_link.reads==door.reads==1 and door.pose_reads==10  # registration + ticks 3,6,...,27
    # Enter the halo based on distance to the cached BOX; refresh immediately,
    # even off the periodic schedule, before deciding the inner 2 m result.
    far[0].root_link.lo[0]=6.4
    far[0].root_link.hi[0]=6.6
    boxes=geom.nearby(np.array([5.,0,0]))
    assert far[0].root_link.reads==1 and far[0].root_link.pose_reads==2 and far[0].root_link.prim_path in boxes.paths
    geom.nearby(np.zeros(3))
    geom.nearby(np.array([5.,0,0]))
    assert far[0].root_link.reads==1 and far[0].root_link.pose_reads==3


def test_eval036_bag_above_bar_allows_only_distal_top_margin(model,kitchen):
    q=kitchen.q
    p=model.geometry(q)[0]
    hand=wb.HANDS[1]
    center=p[hand]
    # Put the pickup point near the front of a table, with the camera just
    # outside its protected margin. The separate camera-collision case must intervene.
    hi=center+[.50,.02,-wb.RADII[hand]-.003]
    lo=hi-[1.,1.,.25]
    bar=scene_object("bar_byvbuc_0",{"base_link":(lo,hi)})
    # Only the registered BDDL bag supplies the pickup position.
    kitchen.bag.get_position_orientation=lambda:(center,None)
    ctrl,acc=kitchen.build(bar,bar=bar)
    a=command(q); a[0]=0
    assert ctrl.step(a,acc) is a and ctrl.accepted==0
    # Taking the bag away restores the full clearance on the identical geometry.
    kitchen.bag.get_position_orientation=lambda:(center+[.22,.02,.02],None)
    assert ctrl.step(a,acc) is not a and ctrl.accepted==1
    del kitchen.bag.get_position_orientation
    assert ctrl.step(a,acc) is not a  # missing evidence -> full margin
    # A different nearby countertop never receives the registered target mask.
    decoy=scene_object("bar_egwapq_0",{"base_link":(lo,hi)})
    kitchen.bag.get_position_orientation=lambda:(center,None)
    strict,acc2=kitchen.build(decoy,bar=bar)
    assert strict.step(a,acc2) is not a
    boxes=ctrl.scene.nearby(np.r_[q[:2],0])
    pts=np.tile(center,(len(wb.SPHERES),1))
    h,_=wb.distances(pts,boxes,bag_center=center)
    original,_=wb.distances(pts,boxes)
    nonhands=np.delete(np.arange(len(pts)),wb.HANDS)
    np.testing.assert_array_equal(h[nonhands],original[nonhands])
    # Keep the true sphere/table penetration even at the authorized place.
    pts[hand,2]-=.013
    assert wb.distances(pts,boxes,bag_center=center)[0][hand,0]==pytest.approx(-.01)
    # A nearby bag never relaxes the vertical side of the same bar.
    pts[hand]=[center[0],hi[1]+.01,hi[2]-.01]
    assert wb.distances(pts,boxes,bag_center=center)[0][hand,0]==wb.distances(pts,boxes)[0][hand,0]


@pytest.mark.parametrize("owner,key,cp",[("bar_byvbuc_0","base_link","right_realsense_link"),
                                          ("oven_ffitak_0","oven_door","base_link")])
def test_eval036_keeps_camera_and_base_corrections_with_ground_layers(model,kitchen,owner,key,cp):
    q=kitchen.q
    i=wb.NAMES_CP.index(cp)
    p=model.geometry(q)[0]
    b=box_at(p,i)
    bounds={"base_link":([8,8,.4],[9,9,1])}
    bounds[key]=(b.lo[0],b.hi[0])
    obstacle=scene_object(owner,bounds,dofs=int(key=="oven_door"))
    # Even a nearby bag does not license camera/base clearance relaxation.
    kitchen.bag.get_position_orientation=lambda:(p[i],None)
    ctrl,acc=kitchen.build(obstacle,bar=obstacle if owner=="bar_byvbuc_0" else None)
    a=command(q)
    out=ctrl.step(a,acc)
    boxes=ctrl.scene.nearby(np.r_[q[:2],0])
    j=boxes.paths.tolist().index(obstacle.links[key].prim_path)
    def clearance(x):
        return wb.distances(model.geometry(next_q(model,q,x))[0],boxes)[0][i,j]
    assert clearance(out)>clearance(a)+1e-6
    receipt=ctrl.receipt()
    assert receipt["accepted_ticks"]==1 and 0<receipt["max_correction_rated"]<=wb.CORRECTION_CAP+1e-12
    assert cp+" × "+obstacle.links[key].prim_path in receipt["top_triggered_pairs"]
    assert not any("lawn_" in path or "paver_" in path for path in receipt["top_triggered_pairs"])


@pytest.mark.parametrize("angle0", [0., .37])
def test_door_pose_projects_all_eight_registered_corners_once(angle0):
    from itertools import product
    lo,hi=np.array([.31,.26,.35]),np.array([1.09,.35,1.57])
    pivot=np.array([.30,.25,.35])
    item=scene_object("oven",{"base_link":(lo,hi),"door":(lo,hi)},dofs=1)
    door=item.links["door"]
    angle=[angle0]; offset=[0.]
    door.get_position_orientation=lambda:(pivot+[offset[0],0,0],
            np.array([0.,0.,np.sin(angle[0]/2),np.cos(angle[0]/2)]))
    micro=obj("microwave");bag=obj("bag")
    geom=wb.LocalGeometry(NS(scene=NS(objects=[item,micro,bag])),dict(microwave=micro,bag=bag))
    def bounds():
        boxes=geom.nearby(np.zeros(3)); ix=list(boxes.paths).index(door.prim_path)
        return boxes.lo[ix],boxes.hi[ix]
    for _ in range(3): bounds()
    offset[0]=.002; angle[0]+=.004 # sub-threshold translation and rotation reuse
    np.testing.assert_array_equal(bounds(),[lo,hi])
    offset[0]=.004; angle[0]=angle0+np.pi/2
    for _ in range(3): lower,upper=bounds()
    pts=np.array(list(product(*zip(lo,hi))))
    # Independent exact +90-degree rigid rotation about a noncentral hinge.
    d=pts-pivot
    pts=pivot+[.004,0,0]+np.stack((-d[:,1],d[:,0],d[:,2]),axis=1)
    assert np.all((pts >= lower-1.e-12) & (pts <= upper+1.e-12))
    np.testing.assert_allclose([lower,upper],[pts.min(0),pts.max(0)],rtol=0,atol=1e-10)
    assert door.reads==1


def test_complete_controller_hot_path_zero_aabb_and_throttled_interaction(kitchen,monkeypatch):
    import sys
    from unittest.mock import Mock
    from types import ModuleType
    # Actual rotating link + near registered microwave and pickup counter cause
    # all three queries to run through Avoidance.step(), not just LocalGeometry.
    for link in kitchen.micro.links.values():
        link.lo,link.hi=np.array([.4,-.7,.5]),np.array([.7,-.4,1.2])
    bar=scene_object("bar_byvbuc_0",{"base_link":([.1,-.7,.3],[.5,-.3,.4])})
    moving=scene_object("oven",{"base_link":([.4,-.7,.1],[.5,-.1,.3])},fixed=False)
    class Bag:
        reads=0
        def get_position_orientation(self): return np.array([.3,-.6,.45]),None
        @property
        def aabb(self):
            self.reads+=1
            raise AssertionError("hot path polled bag.aabb")
    # The fixture captures its original bag; rebind the real registered object explicitly.
    ctrl,acc=kitchen.build(moving,bar,bar=bar)
    bag=Bag()
    ctrl.scene.bag=bag
    states=ModuleType("omnigibson.object_states");states.Open,states.ToggledOn=object(),object()
    base=ModuleType("omnigibson.controllers.controller_base");base.IsGraspingState=NS(TRUE=1)
    monkeypatch.setitem(sys.modules,states.__name__,states)
    monkeypatch.setitem(sys.modules,base.__name__,base)
    marker=Mock(return_value=([.4,-.7,.5],None)); opened=Mock(return_value=True)
    kitchen.micro.states={states.Open:NS(get_value=opened),states.ToggledOn:NS(marker=NS(get_position_orientation=marker))}
    acc.robot.is_grasping=Mock(return_value=0)
    before=sum(link.reads for o in acc.robot.scene.objects for link in o.links.values())
    for _ in range(30):
        ctrl.step(command(kitchen.q),acc)
    assert sum(link.reads for o in acc.robot.scene.objects for link in o.links.values())-before==bag.reads==0
    assert marker.call_count==opened.call_count==10 and acc.robot.is_grasping.call_count==20
    assert ctrl.receipt()["total_ticks"]==30


@pytest.mark.parametrize("name",["base_link","torso_link1","right_arm_link4","right_realsense_link"])
def test_rated_collision_single_tick_reduces_15mm_deficit(model,name):
    i=wb.NAMES_CP.index(name); q=pose(model); a=command(q); a[0]=1.
    start=model.geometry(q)[0]
    lo=start[i]+[wb.RADII[i]+wb.SAFE+.01,-.003,-.003]
    b=wb.Boxes(lo[None,:],(lo+[.025,.006,.006])[None,:],np.array([False]))
    nominal,r0=model.geometry(next_q(model,q,a))
    h=lambda p:wb.distances(p,b)[0][i,0]
    target=.55*min(0.,h(start))
    gap=max(0.,target-h(nominal))
    assert gap==pytest.approx(.015)
    ctrl=wb.Avoidance(model); out=ctrl.correct(a,q,b)
    pts,rots=model.geometry(next_q(model,q,out))
    reduction=1-max(0.,target-h(pts))/gap
    shift=np.linalg.norm(pts[wb.HANDS]-nominal[wb.HANDS],axis=1).max()
    angular=max(np.linalg.norm(_log(r@ref.T)) for r,ref in zip(rots,r0))
    # A wrist-mounted camera cannot always move independently of the task hand.
    assert reduction>=.40 and (shift<.005 if name!="right_realsense_link" else shift<.015)
    assert angular<.035 and 0 < ctrl.peak <= wb.CORRECTION_CAP + 1e-12
    print(f"{name}: deficit={gap:.6f} reduction={reduction:.5f} peak={ctrl.peak:.6f} tcp={shift:.6f}m/{angular:.6f}rad")
