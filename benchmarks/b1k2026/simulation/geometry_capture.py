"""Bounded observation-only export from a physically certified native restore.

Reuses the existing Workbench benchmark job, verified bundle, raw scene,
and OfficialSceneStore. Does not query any model or execute control actions.
Only robot proprio, RGB, sensor calibration and robot/camera frames are
exported; no simulator object-state data is added to policy inputs.
"""
import ast
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import shlex
import subprocess

from benchmarks.b1k2026.data.manifest import digest

MODE = "native_geometry_capture"
RECORDING = "native_geometry_recording_calibration"
MODES = (MODE, RECORDING)
GRAB_STAGE = "task040_1967bff4ce71"
VIEWS = ("head", "left_wrist", "right_wrist")
RECORDING_HW = {"head": (720,720), "left_wrist": (480,480), "right_wrist": (480,480)}
SOURCE_FILES = (
    "benchmarks/b1k2026/simulation/geometry_capture.py",
    "benchmarks/b1k2026/evaluation/stage_bundle.py",
    "benchmarks/b1k2026/simulation/official_stage_store.py",
    "benchmarks/b1k2026/simulation/official_stage_certify.py",
    "benchmarks/b1k2026/simulation/official_replay.py",
    "benchmarks/b1k2026/simulation/official_raw.py",
    "benchmarks/b1k2026/simulation/stage_scene.py",
    "benchmarks/b1k2026/simulation/stage_states.py",
    "benchmarks/b1k2026/simulation/stage_certify.py",
    "benchmarks/b1k2026/simulation/semantic_trace.py",
    "benchmarks/b1k2026/evaluation/task40_predicates.py",
    "benchmarks/b1k2026/stages/registry.py",
)


def resolve_bundle(project, job_id):
    from benchmarks.b1k2026.stages.registry import StageRegistry
    from benchmarks.b1k2026.evaluation.stage_bundle import catalog_root, load_bundle
    from .official_stage_store import PROTOCOL
    registry = StageRegistry.load(catalog_root(project)/"task040.json")
    resolved = load_bundle(project, registry, job_id)
    b = resolved["bundle"]
    if b["protocol"] != PROTOCOL or b["source_episode_id"] != 8180:
        raise ValueError("geometry export requires original certified 8180 native scene")
    rows = [v for v in resolved["certified"].values() if v["stage_id"] == GRAB_STAGE]
    if len(rows) != 1:
        raise ValueError("exact one physically certified grasp occurrence required")
    return registry, resolved, rows[0]


def prepare(manager, request, restore_sources):
    """Use the existing preview/start lifecycle, no new scheduler."""
    from workbench.jobs.benchmarks import local_gpus
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin, B1K2026_BEHAVIOR_REVISION
    if set(request) - {"kind","gpu","notes","episode","mode","capture_job","max_actions"}:
        raise ValueError("unsupported geometry capture request fields")
    if request.get("episode") != 8180 or request.get("max_actions",1) != 1:
        raise ValueError("only one certified 8180 observation; zero actions executed")
    job = request.get("capture_job")
    if not isinstance(job,str) or not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{8}",job):
        raise ValueError("exact completed physical certification job ID required")
    gpu = request.get("gpu")
    if type(gpu) is not int or gpu < 0:
        raise ValueError("explicit local GPU required")
    device = next((x for x in local_gpus() if x["index"] == gpu),None)
    if device is None:
        raise ValueError("selected local GPU missing")
    notes = request.get("notes","")
    if not isinstance(notes,str) or not notes.strip() or len(notes)>500:
        raise ValueError("explicit geometry engineering notes required")
    registry,resolved,row = resolve_bundle(manager.root,job)
    native = B1K2026EvaluationMixin._v12_config()
    revision = subprocess.check_output(["git","-C",str(native["behavior_root"]),
                                        "rev-parse","HEAD"],text=True,timeout=10).strip()
    if revision != B1K2026_BEHAVIOR_REVISION or revision != resolved["bundle"]["identity"]["behavior_revision"]:
        raise ValueError("fixed BEHAVIOR revision changed")
    if not native["behavior_python"].is_file():
        raise ValueError("registered native simulator unavailable")
    sources = sorted(set(restore_sources)|set(SOURCE_FILES))
    frozen = json.loads((resolved["root"]/"restore-spec.json").read_text())
    spec = dict(schema_version=1,protocol="task040-native-geometry-capture-v1",
        requests=frozen["requests"],registry_sha256=registry.sha256,
        behavior_revision=revision,behavior_root=str(native["behavior_root"]),
        python=str(native["behavior_python"]),gpu=gpu,max_actions=1,modes=list(MODES),
        source_sha256={name:digest(manager.root/name) for name in sources},
        geometry_capture=dict(job_id=job,bundle_sha256=resolved["sha256"],
                              occurrence_id=row["occurrence_id"],state_ref=row["state_ref"]))
    argv=["python3","-m","benchmarks.b1k2026.simulation.restore_probe",
          "--spec","{run}/restore-spec.json","--output","{run}/restore.json"]
    return dict(config=dict(kind="b1k2026_stage_restore",benchmark="b1k2026",
                gpu=gpu,category="engineering_test",episode=8180,max_actions=1,
                mode=MODE,notes=notes,capture_job=job),
        title="Task40 · real camera and proprio export",gpu=device,required_free_mb=16000,
        ready=device["free_mb"]>=16000,
        stages=[dict(name="Certified restore · observation only",argv=argv,
                     report="restore.json",spec=spec,spec_file="restore-spec.json")],
        commands=[shlex.join(argv)],source_files=sources)


def array(value):
    import numpy as np
    if hasattr(value,"detach"):
        value=value.detach().cpu().numpy()
    return np.asarray(value)


def finite_array(value,shape,name):
    import numpy as np
    x=array(value)
    if x.shape!=shape or not np.isfinite(x).all():
        raise ValueError(f"invalid real sensor {name}: {x.shape}, expected {shape}")
    return x


def read_sensor(sensor, hw):
    """Actual runtime K and projection; native formula checked independently."""
    import numpy as np
    p=sensor.camera_parameters
    wh=finite_array(p["renderProductResolution"],(2,),"renderProductResolution")
    w,h=map(int,wh)
    if (h,w)!=tuple(hw) or not np.array_equal(wh,[w,h]):
        raise ValueError(f"camera render resolution differs from RGB: {(h,w)} vs {hw}")
    P=finite_array(array(p["cameraProjection"]).reshape(4,4),(4,4),"cameraProjection")
    K=finite_array(sensor.intrinsic_matrix,(3,3),"intrinsic_matrix")
    measured=np.array([[P[0,0]*w/2,0,(1-P[0,2])*w/2],
                       [0,P[1,1]*h/2,(1-P[1,2])*h/2],[0,0,1]])
    if min(K[0,0],K[1,1])<=0 or not np.allclose(K,measured,rtol=1e-6,atol=1e-4):
        raise ValueError("live sensor K disagrees with native projection")
    if p.get("cameraModel") not in ("pinhole","perspective"):
        raise ValueError(f"unverified camera projection model: {p.get('cameraModel')!r}")
    pos,quat=sensor.get_position_orientation()
    return dict(intrinsic=K.tolist(),cameraProjection=P.tolist(),
        renderProductResolution=[w,h],cameraModel=p["cameraModel"],
        cameraViewTransform=finite_array(array(p["cameraViewTransform"]).reshape(4,4),
                                        (4,4),"cameraViewTransform").tolist(),
        sensor_name=sensor.name,sensor_prim_path=str(sensor.prim_path),
        world_position=finite_array(pos,(3,),"camera position").tolist(),
        world_quaternion=finite_array(quat,(4,),"camera orientation").tolist(),
        source="VisionSensor.intrinsic_matrix and actual camera_parameters",
        resolution_evidence=f"runtime renderProductResolution={w}x{h}")


def sensor_map(robot,roles):
    if set(roles)!=set(VIEWS):
        raise ValueError("unexpected actual native camera roles")
    result={}
    for key in VIEWS:
        name=roles[key]
        if name not in robot.sensors:
            raise ValueError("native camera sensor missing: "+name)
        result[key]=robot.sensors[name]
    return result


def capture_observation(env,robot,roles,render,*,include_proprio=True):
    """Exactly the four raw observation arrays consumed by N1.7 wrapper."""
    import numpy as np
    from omnigibson.eval.utils.eval_utils import flatten_obs_dict
    sensors=sensor_map(robot,roles)
    # Initializing camera params annotators can render several times. Do
    # that before obtaining the final synchronized RGB/proprio observation.
    for sensor in sensors.values():
        _=sensor.camera_parameters
    for _ in range(3):
        render()
    observations,_=env.get_obs()
    flat=flatten_obs_dict(observations[0])
    data={}
    if include_proprio:
        proprio_key=f"{robot.name}::proprio"
        q=finite_array(flat[proprio_key],(61,),"raw proprio")
        if q.dtype!=np.float32:
            raise ValueError(f"unexpected native proprio dtype {q.dtype}")
        direct,_=robot.get_proprioception()
        if not np.array_equal(q,array(direct)):
            raise ValueError("actual policy proprio differs from robot readback")
        data[proprio_key]=q.copy()
    calibration={}
    for key in VIEWS:
        obs_key=f"{robot.name}::{roles[key]}::rgb"
        rgb=array(flat[obs_key])
        if rgb.ndim!=3 or rgb.shape[-1] not in (3,4) or rgb.dtype!=np.uint8:
            raise ValueError(f"unexpected actual RGB {obs_key}: {rgb.shape}/{rgb.dtype}")
        # Preserve original RGBA if present; native B1KPolicyWrapper slices RGB.
        data[obs_key]=rgb.copy()
        h,w=rgb.shape[:2]
        calibration[key]={f"{h}x{w}":read_sensor(sensors[key],(h,w))}
    return data,calibration


def robot_evidence(robot,sensors):
    """Read actual robot-only USD frames and observed joint mappings for audit."""
    import numpy as np
    import omnigibson as og
    from pxr import Usd,UsdGeom
    cache=UsdGeom.XformCache(Usd.TimeCode.Default())
    stage=og.sim.stage
    units=float(UsdGeom.GetStageMetersPerUnit(stage))
    root_p,root_q=robot.get_position_orientation()
    joint_names=list(robot.joints)
    positions=array(robot.get_joint_positions())
    raw,_=robot.get_proprioception()
    raw=array(raw)
    if positions.shape!=(len(joint_names),):
        raise ValueError("actual robot joint index layout changed")
    # The pinned Robot._get_proprioception_dict builds these exact groups
    # from the actual control indices. Verify their numeric values against
    # the actual 61D observation, rather than guessing URDF joint ordering.
    groups={"left_arm":(3,10,robot.arm_control_idx["left"]),
            "left_gripper":(24,26,robot.gripper_control_idx["left"]),
            "right_arm":(28,35,robot.arm_control_idx["right"]),
            "right_gripper":(49,51,robot.gripper_control_idx["right"]),
            "torso":(53,57,robot.trunk_control_idx)}
    mapping={}
    group_evidence={}
    for key,(a,b,idx) in groups.items():
        indices=array(idx).astype(int)
        if indices.shape!=(b-a,) or not np.array_equal(raw[a:b],positions[indices]):
            raise ValueError("actual physical joint/proprio mapping mismatch: "+key)
        names=[joint_names[i] for i in indices]
        mapping.update({n:a+j for j,n in enumerate(names)})
        group_evidence[key]=dict(raw_slice=[a,b],joint_indices=indices.tolist(),
                                 joint_names=names,raw_values=raw[a:b].tolist())
    controller_evidence={}
    for key,indices in robot.controller_action_idx.items():
        joint_indices=array(robot.controller_joint_idx[key]).astype(int)
        controller_evidence[key]=dict(action_indices=array(indices).tolist(),
                joint_indices=joint_indices.tolist(),joint_names=[joint_names[i] for i in joint_indices])
    links={}
    for name,link in robot.links.items():
        p,q=link.get_position_orientation()
        links[name]=dict(prim_path=str(link.prim_path),position=array(p).tolist(),
                         quaternion=array(q).tolist())
    mounts={}
    for key,sensor in sensors.items():
        prim=stage.GetPrimAtPath(str(sensor.prim_path))
        if not prim.IsValid() or not prim.IsA(UsdGeom.Camera):
            raise ValueError("actual sensor USD camera prim missing: "+key)
        parents=[(name,link) for name,link in robot.links.items()
                 if prim.GetPath().HasPrefix(stage.GetPrimAtPath(str(link.prim_path)).GetPath())]
        if not parents:
            raise ValueError("no actual robot link ancestor for camera: "+key)
        name,link=max(parents,key=lambda pair:len(str(pair[1].prim_path)))
        lp=stage.GetPrimAtPath(str(link.prim_path))
        world_link=np.array(cache.GetLocalToWorldTransform(lp)).T
        world_camera=np.array(cache.GetLocalToWorldTransform(prim)).T
        relative=np.linalg.inv(world_link)@world_camera
        relative[:3,3]*=units
        optical=relative@np.diag([1.,-1.,-1.,1.])
        r=optical[:3,:3]
        if not np.allclose(r.T@r,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(r),1,atol=1e-5):
            raise ValueError("nonrigid actual USD camera mount "+key)
        mounts[key]=dict(link=name,usd_link_prim=str(lp.GetPath()),
            usd_camera_prim=str(prim.GetPath()),link_from_optical=optical.tolist())
    return dict(robot_name=robot.name,robot_model=robot.model,stage_meters_per_unit=units,
        robot_world_position=array(root_p).tolist(),robot_world_quaternion=array(root_q).tolist(),
        joint_names=joint_names,joint_positions=positions.tolist(),links=links,mounts=mounts,
        proprio_groups=list(robot._proprio_obs),raw_joint_state_indices=mapping,
        proprio_joint_groups=group_evidence,controller_evidence=controller_evidence,
        eef_link_names=dict(robot.eef_link_names))


def export_robot_stage(robot,path):
    """Flatten actual robot subtree only, for independently checking camera mounts.

    No scene objects or target states are exported. The output is evidence,
    never a policy feature or replacement for the original URDF.
    """
    import omnigibson as og
    from pxr import Sdf,Usd
    stage=og.sim.stage
    robot_path=Sdf.Path(str(robot.prim_path))
    flat=stage.Flatten()
    dst=Usd.Stage.CreateNew(str(path))
    parent=robot_path.GetParentPath()
    if parent!=Sdf.Path.absoluteRootPath:
        dst.DefinePrim(str(parent),"Xform")
    if not Sdf.CopySpec(flat,robot_path,dst.GetRootLayer(),robot_path):
        raise ValueError("could not copy actual robot-only USD subtree")
    from pxr import UsdGeom
    UsdGeom.SetStageMetersPerUnit(dst,UsdGeom.GetStageMetersPerUnit(stage))
    dst.GetRootLayer().Save()
    if not path.is_file():
        raise ValueError("robot-only USD export missing")
    return digest(path)


def run(spec,output,write):
    import numpy as np
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import seed_everything
    from .stage_scene import load_raw_scene
    from .official_stage_store import OfficialSceneStore
    from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
    project=Path(__file__).resolve().parents[3]
    frozen=spec["geometry_capture"]
    registry,resolved,row=resolve_bundle(project,frozen["job_id"])
    if (resolved["sha256"]!=frozen["bundle_sha256"] or
            registry.sha256!=spec["registry_sha256"] or
            row["occurrence_id"]!=frozen["occurrence_id"] or row["state_ref"]!=frozen["state_ref"]):
        raise ValueError("certification identity changed after preview")
    bundle=resolved["bundle"]
    entry=bundle["entries"][row["occurrence_id"]]
    root=output.parent
    report=dict(mode=MODE,passed=False,execution_verified=False,control_actions=0,
                source_job=frozen["job_id"],bundle_sha256=resolved["sha256"],
                snapshot_sha256=entry["state_sha256"],source_sha256=spec["source_sha256"])
    write(output,report)
    seed_everything(bundle["settings"]["seed"])
    env,robot,identity,_,roles=load_raw_scene(bundle["raw_request"],spec["behavior_root"],
        registry.sha256,bundle["identity"]["behavior_revision"])
    if identity!=bundle["identity"]:
        raise ValueError("actual scene/controller/assets differ from certification")
    store=OfficialSceneStore(resolved["root"]/"snapshots",og.sim,env,robot,identity)
    env.reset()
    restore=store.restore(entry)
    predicates=Task40Predicates(env.scene,robot,bundle["goals"])
    if not predicates.precondition(dict(stage_id=GRAB_STAGE,goal_ref=row["goal_ref"])) or predicates.goal(row["goal_ref"]):
        raise ValueError("restored grasp precondition/goal differs from certified boundary")
    data,calibration=capture_observation(env,robot,roles,og.sim.render)
    # Readback after camera annotator initialization/render: no physics/control.
    if not predicates.precondition(dict(stage_id=GRAB_STAGE,goal_ref=row["goal_ref"])) or predicates.goal(row["goal_ref"]):
        raise ValueError("grasp state changed during observation capture")
    evidence=robot_evidence(robot,sensor_map(robot,roles))
    npz=root/"native_observation.npz"
    usd=root/"robot-only.usda"
    for path in (npz,usd,root/"native_observation_receipt.json",root/"native_camera_calibration.json",root/"native_robot_evidence.json"):
        if path.exists():
            raise ValueError("fresh isolated geometry capture files required")
    np.savez_compressed(npz,**data)
    usd_sha=export_robot_stage(robot,usd)
    write(root/"native_camera_calibration.json",dict(cameras=calibration,
            behavior_revision=spec["behavior_revision"],profile="certified_native_serving",
            recording_calibration_complete=False))
    write(root/"native_robot_evidence.json",dict(evidence,robot_only_usd_sha256=usd_sha))
    receipt=dict(source="native_simulator_observation",source_job=frozen["job_id"],
        capture_job=root.name,snapshot_sha256=entry["state_sha256"],sha256=digest(npz),
        captured_at=datetime.now(timezone.utc).isoformat(),
        arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in data.items()},
        calibration_sha256=digest(root/"native_camera_calibration.json"),
        robot_evidence_sha256=digest(root/"native_robot_evidence.json"),
        robot_only_usd_sha256=usd_sha,control_actions=0)
    write(root/"native_observation_receipt.json",receipt)
    report.update(passed=True,restore=restore,observation=receipt,
        serving_calibration=calibration,
        recording_calibration_complete=False,
        reason="Actual native serving observation/calibration captured; recording-resolution calibration requires separate verified source.")
    write(output,report)
    return 0


def recording_sensor_config(script):
    """Read the actual official recording configuration, not legacy K."""
    tree=ast.parse(Path(script).read_text())
    matches=[node.value for node in ast.walk(tree) if isinstance(node,ast.Assign)
             and any(isinstance(t,ast.Name) and t.id=="robot_sensor_config" for t in node.targets)]
    if len(matches)!=1:
        raise ValueError("official recording camera configuration changed")
    config=ast.literal_eval(matches[0])
    default=config["VisionSensor"]["sensor_kwargs"]
    head=config["zed_link:Camera:0"]["sensor_kwargs"]
    if ((default["image_height"],default["image_width"])!=RECORDING_HW["left_wrist"]
            or (head["image_height"],head["image_width"])!=RECORDING_HW["head"]):
        raise ValueError("official recording resolution differs from actual dataset metadata")
    return config


def run_recording(spec,output,write):
    """Separate native playback process, actual official recording optics.

    The official playback wrapper supplies the recording camera setup. Stop
    at its first before-action callback, before any recorded action is
    executed. Do not declare that this measures historical dataset optics
    until the caller cross-checks dataset provenance and camera poses.
    """
    import omnigibson as og
    from omnigibson.macros import gm
    from omnigibson.envs import HDF5PlaybackWrapper
    from omnigibson.eval.utils.eval_utils import PROPRIOCEPTION_INDICES,flatten_obs_dict
    from .official_raw import matching_group
    from .official_replay import callback_boundary,EndProbe
    project=Path(__file__).resolve().parents[3]
    frozen=spec["geometry_capture"]
    registry,resolved,row=resolve_bundle(project,frozen["job_id"])
    if (resolved["sha256"]!=frozen["bundle_sha256"] or registry.sha256!=spec["registry_sha256"]
            or row["state_ref"]!=frozen["state_ref"]):
        raise ValueError("recording calibration source identity changed")
    bundle=resolved["bundle"]
    raw=bundle["raw_request"]
    source=bundle["official_source"]
    if digest(source["path"])!=source["sha256"] or not source["same_as_audited_raw"]:
        raise ValueError("official recording raw source mismatch")
    group=matching_group(source["path"],raw["raw_path"],raw["raw_group"])
    script=Path(spec["behavior_root"])/"OmniGibson/scripts/learning/replay_obs.py"
    config=recording_sensor_config(script)
    module_spec=importlib.util.spec_from_file_location("geometry_official_replay_obs",script)
    official=importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(official)
    task=official._get_task_name_from_task_id(40)
    scene=official._load_challenge_available_tasks()[task][0]["scene_model"]
    full=official._find_full_scene_file(task,scene)
    rooms=official._load_room_instances(task)
    target=output.parent/"geometry-recording-playback.hdf5"
    if target.exists():
        raise ValueError("fresh isolated recording calibration output required")
    gm.ENABLE_TRANSITION_RULES=False
    gm.VISUAL_ONLY=True
    report=dict(mode=RECORDING,passed=False,execution_verified=False,control_actions=0,
        source_job=frozen["job_id"],bundle_sha256=resolved["sha256"],
        recording_script_sha256=digest(script),sensor_config=config,
        official_source_sha256=source["sha256"],matched_group=group)
    write(output,report)
    env=HDF5PlaybackWrapper.create_from_hdf5(input_path=source["path"],output_path=str(target),
        full_scene_file=full,load_room_instances=rooms,robot_sensor_config=config,
        robot_proprio_keys=list(PROPRIOCEPTION_INDICES["R1Pro"].keys()),
        robot_obs_modalities=["proprio","rgb","depth_linear"],
        n_render_iterations=1,flush_every_n_steps=0,flush_every_n_traj=1,
        include_contacts=False,include_robot_control=False,include_task=True,overwrite=False)
    env.load_observation_space()
    count=0
    def callback():
        nonlocal count
        frame,phase=callback_boundary(count,env.current_episode_step_count)
        count+=1
        if phase!="before_action":
            return
        if frame!=0:
            raise ValueError("recording calibration missed first before-action boundary")
        robot=env.robots[0][0]
        roles={key:robot.name+":"+link for key,link in
            {"head":"zed_link:Camera:0","left_wrist":"left_realsense_link:Camera:0",
             "right_wrist":"right_realsense_link:Camera:0"}.items()}
        data,calibration=capture_observation(env.env,robot,roles,og.sim.render,include_proprio=False)
        for key in VIEWS:
            expected=f"{RECORDING_HW[key][0]}x{RECORDING_HW[key][1]}"
            if set(calibration[key])!={expected}:
                raise ValueError("actual recording camera resolution changed: "+key)
        path=output.parent/"recording_camera_calibration.json"
        if path.exists():
            raise ValueError("fresh recording calibration output required")
        write(path,dict(cameras=calibration,profile="official_recording_reconstruction",
                        recording_script_sha256=digest(script),sensor_config=config,
                        official_source_sha256=source["sha256"]))
        report.update(passed=True,recording_calibration_sha256=digest(path),
                      recording_calibration=calibration,callback_frame=frame)
        write(output,report)
        raise EndProbe()
    try:
        env.playback_episode(episode_id=int(group.split("_")[1]),record_data=False,
            post_state_update_callback=callback)
    except EndProbe:
        pass
    return 0 if report["passed"] else 1


def combine_calibration(root):
    """Combine actual measurements only after both isolated processes passed."""
    import numpy as np
    root=Path(root)
    serving=json.loads((root/"native_camera_calibration.json").read_text())
    recording=json.loads((root/"recording_camera_calibration.json").read_text())
    combined={}
    for key in VIEWS:
        entries=dict(serving["cameras"][key])
        for hw,value in recording["cameras"][key].items():
            if hw in entries and not np.allclose(entries[hw]["intrinsic"],value["intrinsic"],rtol=1e-6,atol=1e-4):
                raise ValueError("same-resolution recording/serving intrinsics differ: "+key)
            entries[hw]=value
        combined[key]=entries
    path=root/"geometry_camera_calibration.json"
    if path.exists():
        raise ValueError("fresh combined calibration output required")
    path.write_text(json.dumps(dict(cameras=combined,recording_provenance=recording,
        serving_calibration_sha256=digest(root/"native_camera_calibration.json"),
        recording_calibration_sha256=digest(root/"recording_camera_calibration.json"),
        historical_dataset_calibration_verified=False),indent=2)+"\n")
    return dict(path=path.name,sha256=digest(path),
        historical_dataset_calibration_verified=False)
