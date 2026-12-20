"""Cloud-safe unit coverage of the native full-task tactile artifact contract."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from benchmarks.b1k2026.evaluation.full_task_tactile import FullTaskTactile
from workbench.artifacts.episode_diagnostics import _full_tactile_artifact

NAMES=tuple(f"{side}_gripper_finger_link{i}" for side in ("left","right") for i in (1,2))
def missing(reason):
    return dict(schema="b1k_flexitac_taxels_v1",available=False,shape=[4,12,32],reason=reason)
def frame(robot,*,include_outline=False):
    return dict(schema="b1k_flexitac_taxels_v1",available=True,shape=[4,12,32],
                channels={name:dict(available=True,geometry={"support_mask_hex":"ff"*48},
                              values=[robot]+[0]*383,normalized_values=[99]*384) for name in NAMES})
def write(tmp_path, sensor=frame):
    with patch.dict(sys.modules,{"benchmarks.b1k2026.evaluation.flexitac":
                    SimpleNamespace(sample_robot=sensor,unavailable=missing)}):
        artifact=FullTaskTactile(tmp_path,303,1)
        for step in range(1,15):
            artifact.sample(step,step,terminal=step==14)
        return artifact.finish(14)

def test_round_trip_and_hash_bound_coverage(tmp_path):
    receipt=write(tmp_path)
    native=dict(instance_id=303,rollout_id=1,steps=14)
    assert _full_tactile_artifact(tmp_path,native,receipt,decode=False)
    data=_full_tactile_artifact(tmp_path,native,receipt)
    assert data["sample_stride"]==6
    assert [x["tick"] for x in data["frames"]]==[1,6,12,14]
    assert [x["pads"][0][:2] for x in data["frames"]]==["01","06","0c","0e"]
    assert b"normalized_values" not in (tmp_path/receipt["relative"]).read_bytes()
    with pytest.raises(ValueError,match="receipt"):
        _full_tactile_artifact(tmp_path,dict(native,instance_id=304),receipt)
    with (tmp_path/receipt["relative"]).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError,match="hash"):
        _full_tactile_artifact(tmp_path,native,receipt)

def test_missing_sensor_is_not_zero_force(tmp_path):
    receipt=write(tmp_path,lambda _,**kw:missing("simulated sensor missing"))
    native=dict(instance_id=303,rollout_id=1,steps=14)
    assert not _full_tactile_artifact(tmp_path,native,receipt,decode=False)
    data=_full_tactile_artifact(tmp_path,native,receipt)
    assert data["summary"]["available_frames"]==0
    assert all(row["pads"]==[None]*4 for row in data["frames"])

def test_interrupted_artifact_not_published(tmp_path):
    artifact=FullTaskTactile(tmp_path,303,1)
    assert artifact.finish(6) is None
    assert not artifact.path.exists() and not artifact.tmp.exists()

def test_metric_default_writes_same_tick_without_mutating_policy_io(tmp_path):
    from benchmarks.b1k2026.evaluation import progress
    seen=[]
    class Legacy:
        status=None
        current=None
        def __init__(self,accessor): pass
        def reset(self): pass
        def step(self): pass
        def snapshot(self): return {}
    def measure(robot,*,include_outline=False):
        assert include_outline is True
        seen.append(robot.tick)
        return frame(robot.tick)
    robot=SimpleNamespace(tick=0,arm_names=(),
                          get_position_orientation=lambda:([0,0,0],[0,0,0,1]),
                          get_joint_positions=lambda:[1,2],get_joint_velocities=lambda:[0,0])
    accessor=SimpleNamespace(robot=robot,success=False,shared_env=SimpleNamespace(task=SimpleNamespace(
        activity_natural_language_goal_conditions=[],_termination_config={})))
    obs={"rgb":"unchanged"}
    action=[.2,.3]
    with patch.object(progress,"LegacyProgress",Legacy),patch.dict(sys.modules,{
            "benchmarks.b1k2026.evaluation.flexitac":SimpleNamespace(sample_robot=measure,unavailable=missing)}):
        metric=progress.TaskProgressMetric(accessor,SimpleNamespace(instance_id=303),tmp_path,
                                           lambda:1,100,capture_motion=True)
        metric.reset()
        for tick in range(1,9):
            robot.tick=tick
            metric.step(action=action,obs=obs)
        extra=metric.aggregate()["workbench"]
    assert action==[.2,.3] and obs=={"rgb":"unchanged"}
    assert seen==[1,6,8]
    assert extra["common_motion"]["steps"]==extra["full_task_tactile"]["steps"]==8


def test_extra_outline_is_explicit_and_bound_to_same_frame(tmp_path):
    def sensor(tick,*,include_outline=False):
        assert include_outline is True
        f=frame(tick)
        pad=f["channels"][NAMES[1]]
        pad["geometry"].update(outline_status="measured_lattice",outline_extension=dict(
            encoding="grid_row_col_i8_depth_i16le",count=2,cells_hex="0020000001210000"))
        if tick in (1,12):
            pad["outline_values_hex"]="0012" if tick==1 else "ab00"
        elif tick==14:
            # A malformed truncated value must not become a purple measured zero.
            pad["outline_values_hex"]="00"
        return f
    receipt=write(tmp_path,sensor)
    data=_full_tactile_artifact(tmp_path,dict(instance_id=303,rollout_id=1,steps=14),receipt)
    assert data["shape"]==[4,12,32]
    assert data["summary"]["pad_statistics"][NAMES[1]]["geometry"]["outline_extension"]["count"]==2
    assert [v.get("outline_pads") for v in data["frames"]]==[[None,"0012",None,None],None,[None,"ab00",None,None],None]
    assert all(len(p)==768 for row in data["frames"] for p in row["pads"])


def test_outline_projection_never_changes_baseline_cells():
    np=pytest.importorskip("numpy")
    from benchmarks.b1k2026.evaluation.flexitac import fit_v2_distal_surface
    p=np.array([[-.011,-.014,-.041],[.011,-.014,-.050],
                [.011,-.015,.019],[-.011,-.015,.019]],dtype=np.float32)
    f=np.array([(0,1,2),(0,2,3)])
    old,pts,mask=fit_v2_distal_surface(p,f,1)
    new,same_pts,same_mask,extra=fit_v2_distal_surface(p,f,1,include_outline=True)
    assert all(new[k]==v for k,v in old.items())
    assert np.array_equal(pts,same_pts) and np.array_equal(mask,same_mask)
    e=new["outline_extension"]
    packed=np.frombuffer(bytes.fromhex(e["cells_hex"]),dtype=[("row","i1"),("col","i1"),("depth_um","<i2")])
    assert len(packed)==len(extra)==e["count"]>0
    assert np.all((packed["row"]<0)|(packed["row"]>=12)|(packed["col"]<0)|(packed["col"]>=32))
    assert np.allclose(extra[:,[0,2]],np.array(old["low_m"])+(np.stack([packed["row"],packed["col"]],axis=1)+.5)*.002,atol=1e-8)


def test_future_sampling_retains_old_warp_indices_and_records_added_cells():
    np=pytest.importorskip("numpy")
    from benchmarks.b1k2026.evaluation import flexitac as tactile
    scene=object()
    mesh=(np.array([[0.,0.,0.],[.01,0.,0.],[0.,0.,.01]]),np.array([[0,1,2]]))
    links={name:SimpleNamespace(prim_path="/robot/"+name,collision_mesh_cpu_data=mesh,
             get_position_orientation=lambda:([0.,0.,0.],[0.,0.,0.,1.])) for name in NAMES}
    robot=SimpleNamespace(scene=scene,links=links,link_prim_paths={p.prim_path for p in links.values()})
    outer="/World/scene_0/body"
    api=SimpleNamespace(_PATH_TO_IDX={outer:0},_link_mesh_cache={outer:object()},
                        POSES_GPU=SimpleNamespace(device="test-only"),LINK_MESH_IDS=object())
    og=SimpleNamespace(sim=SimpleNamespace(scenes=[scene],get_physics_dt=lambda:1/120))
    shapes=[]
    class Buf:
        def __init__(self,x):self.x=np.asarray(x)
        def numpy(self):return self.x
    class WarpProbe:
        vec3="v";int32="i";float32="f"
        @staticmethod
        def array(x,**_):return Buf(x)
        @staticmethod
        def zeros(n,**_):return Buf(np.zeros(n))
        @staticmethod
        def full(n,value,**_):return Buf(np.full(n,value,dtype=float))
        @staticmethod
        def launch(kernel,*,dim,inputs,device):
            assert device=="test-only" and dim[0]==len(inputs[0].x)
            shapes.append(dim)
            result=inputs[4].x
            result[:1536]=.25
            result[1536:]=.5
            inputs[7].x[:]=1
    def fit(vertices,faces,finger,*,include_outline=False):
        g={"support_mask_hex":"ff"*48}
        baseline=(g,np.zeros((384,3)),np.ones(384,dtype=bool))
        if not include_outline:return baseline
        extra=np.zeros((2 if finger==2 else 0,3))
        if len(extra):g["outline_extension"]=dict(encoding="grid_row_col_i8_depth_i16le",count=2,cells_hex="0020000001210000")
        return (*baseline,extra)
    with patch.dict(sys.modules,{"omnigibson":og,"omnigibson.utils.usd_utils":SimpleNamespace(RigidBodyViewAPI=api)}), \
         patch.object(tactile,"wp",WarpProbe), patch.object(tactile,"_taxel_mesh_depth",object(),create=True), \
         patch.object(tactile,"positive_control",lambda device:None), patch.object(tactile,"contact_evidence",lambda *a:{}), \
         patch.object(tactile,"fit_v2_distal_surface",fit), patch.object(tactile,"_PAD_CACHE",{}):
        legacy=tactile.sample_robot(robot)
        updated=tactile.sample_robot(robot,include_outline=True)
    assert legacy["available"] is True and updated["available"] is True,updated
    assert legacy["shape"]==updated["shape"]==[4,12,32] and shapes==[(1536,1),(1540,1)]
    assert all(legacy["channels"][k]["values"]==updated["channels"][k]["values"] for k in NAMES)
    assert [updated["channels"][k].get("outline_values_hex") for k in NAMES]==[None,"8080",None,"8080"]


def test_outline_projection_error_does_not_hide_legacy_taxels():
    np=pytest.importorskip("numpy")
    from benchmarks.b1k2026.evaluation import flexitac
    p=np.array([[-.011,-.014,-.041],[.011,-.014,-.050],
                [.011,-.015,.019],[-.011,-.015,.019]],dtype=np.float32)
    f=np.array([(0,1,2),(0,2,3)])
    old,pts,mask=flexitac.fit_v2_distal_surface(p,f,1)
    with patch.object(flexitac,"outline_extension",side_effect=ValueError("isolated fixture")):
        new,x,valid,extra=flexitac.fit_v2_distal_surface(p,f,1,include_outline=True)
    assert np.array_equal(x,pts) and np.array_equal(valid,mask)
    assert len(extra)==0 and new["outline_status"]=="bounded_geometry_unavailable"
    assert "outline_extension" not in new and all(new[k]==v for k,v in old.items())
