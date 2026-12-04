"""Strict observation-only R1Pro FK and camera geometry input provider.

No embedded calibration constants: supply a reviewed manifest tied to actual
URDF/USD assets, raw state ordering, optical convention, and RGB resolution.
The same provider is used in dataset and serving paths. The manifest is not
proof of calibration; real recorded pose/FK and optical reprojection checks
are mandatory before accepting the method.
"""
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .kinematic_camera_geometry import CameraView, pack_image_rays

CAMERA_KEYS = {
    "head": "observation.robot2cam_pose.zed_link_camera_0",
    "left_wrist": "observation.robot2cam_pose.left_realsense_link_camera_0",
    "right_wrist": "observation.robot2cam_pose.right_realsense_link_camera_0",
}
RAW_STATE = "observation.state"
RAW_COLUMNS = (RAW_STATE, *CAMERA_KEYS.values())
METADATA_KEY = "r1pro_geometry"


def finite(value, shape, name):
    x = np.asarray(value, dtype=np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"missing/invalid {name}: expected {shape}, got {x.shape}")
    return x


def rigid(value, name):
    x = finite(value, (4, 4), name)
    r = x[:3, :3]
    if not (np.allclose(x[3], [0, 0, 0, 1], atol=1e-7)
            and np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(r), 1, atol=1e-6)):
        raise ValueError(f"{name} must be a proper rigid transform")
    return x


def transform(r, p):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, p
    return t


def axis_rotation(axis, angle):
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle)*k + (1-math.cos(angle))*(k@k)


def urdf_origin(element):
    if element is None:
        return np.eye(4)
    xyz = finite([float(x) for x in element.get("xyz", "0 0 0").split()], (3,), "xyz")
    roll, pitch, yaw = finite([float(x) for x in element.get("rpy", "0 0 0").split()], (3,), "rpy")
    r = (axis_rotation([0,0,1], yaw) @ axis_rotation([0,1,0], pitch)
         @ axis_rotation([1,0,0], roll))
    return transform(r, xyz)


def pose7_to_base_optical(value, direction, quaternion_order, camera_from_optical):
    p = finite(value, (7,), "recorded robot2cam_pose")
    q = p[3:]
    if quaternion_order == "wxyz":
        q = q[[1,2,3,0]]
    elif quaternion_order != "xyzw":
        raise ValueError("quaternion ordering must be explicitly verified")
    norm = np.linalg.norm(q)
    if abs(norm - 1) > 1e-3:
        raise ValueError("recorded quaternion is not unit length")
    x,y,z,w = q/norm
    r = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    t = transform(r,p[:3])
    if direction == "camera_from_base":
        t = np.linalg.inv(t)
    elif direction != "base_from_camera":
        raise ValueError("recorded transform direction must be verified")
    return rigid(t @ rigid(camera_from_optical, "camera_from_optical"),
                 "base_from_optical")


def compare_pose(recorded, expected):
    translation = np.linalg.norm(recorded[:3,3]-expected[:3,3])
    delta = expected[:3,:3].T @ recorded[:3,:3]
    angle = math.degrees(math.acos(np.clip((np.trace(delta)-1)/2,-1,1)))
    return float(translation), float(angle)


def _asset(root, entry):
    p = (root / entry["path"]).resolve()
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual != entry["sha256"]:
        raise ValueError(f"asset hash mismatch: {p}")
    return p


class R1ProGeometry:
    """URDF bipartite joint/link tree rooted at the verified robot base.

    Select only observed chains. Unobserved movable joints are rejected, not
    silently set to zero. A fixed physical mount can be declared only in
    the reviewed asset/calibration contract; no object poses are accepted.
    """
    def __init__(self, spec_path):
        self.path = Path(spec_path).resolve()
        self.spec = json.loads(self.path.read_text())
        s = self.spec
        if s["schema"] != "r1pro-geometry-v1":
            raise ValueError("unsupported geometry schema")
        if not isinstance(s["evidence"], dict) or not all(s["evidence"].get(k)
                for k in ("state_mapping","camera_intrinsics","camera_mounts","pose_convention","token_order")):
            raise ValueError("missing geometry provenance")
        if set(s["cameras"]) != set(CAMERA_KEYS):
            raise ValueError("exactly the three R1Pro cameras required")
        if not (0 < s["pose_tolerance_m"] <= .02 and 0 < s["pose_tolerance_deg"] <= 3):
            raise ValueError("explicit bounded FK/recorded-pose tolerances required")
        urdf = _asset(self.path.parent, s["urdf"])
        # USD mounting source is independently hash-pinned even when the
        # derived link_from_optical matrices are stored in this manifest.
        _asset(self.path.parent, s["usd"])
        robot = ET.parse(urdf).getroot()
        links = {x.attrib["name"] for x in robot.findall("link")}
        root = s["base_link"]
        if root not in links:
            raise ValueError("base link absent from URDF")
        incoming = {}
        for j in robot.findall("joint"):
            child = j.find("child").attrib["link"]
            if child in incoming:
                raise ValueError("URDF is not a tree")
            incoming[child] = j
        requested = set(s["links"]) | {c["link"] for c in s["cameras"].values()}
        needed = {root}
        for link in requested:
            trail = set()
            while link != root:
                if link in trail or link not in incoming:
                    raise ValueError(f"link not reachable from verified base: {link}")
                trail.add(link)
                needed.add(link)
                link = incoming[link].find("parent").attrib["link"]
        self.nodes = [("link",root)]
        self.parents = [-1]
        self.attrs = [[1,0,0,0,0,0,0,0,0,0,0]]
        self.joints = []
        self.link_indices = {root:0}
        self.joint_indices = {}
        remaining = needed - {root}
        raw_map = s["joint_state_indices"]
        if any(type(i) is not int or not 0 <= i < 61 for i in raw_map.values()):
            raise ValueError("joint state mapping must index raw 61D observation")
        if len(set(raw_map.values())) != len(raw_map):
            raise ValueError("joint state indices must be unique")
        while remaining:
            ready = sorted(c for c in remaining
                           if incoming[c].find("parent").attrib["link"] in self.link_indices)
            if not ready:
                raise ValueError("non-topological URDF chain")
            for child in ready:
                j = incoming[child]
                name, kind = j.attrib["name"], j.attrib["type"]
                if kind not in ("fixed","revolute","continuous","prismatic"):
                    raise ValueError(f"unsupported joint {name}: {kind}")
                parent = self.link_indices[j.find("parent").attrib["link"]]
                axis_el = j.find("axis")
                axis = finite([float(x) for x in (axis_el.get("xyz") if axis_el is not None else "1 0 0").split()],(3,),name)
                if kind != "fixed" and np.linalg.norm(axis) < 1e-9:
                    raise ValueError(f"zero joint axis: {name}")
                axis = axis/np.linalg.norm(axis) if np.linalg.norm(axis) else axis
                if kind == "fixed":
                    axis = np.zeros(3)
                limit = j.find("limit")
                has_limit = kind in ("revolute","prismatic")
                if has_limit and (limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib):
                    raise ValueError(f"missing limits: {name}")
                low, high = (float(limit.attrib["lower"]),float(limit.attrib["upper"])) if has_limit else (0.,0.)
                mimic = j.find("mimic")
                if mimic is not None and kind != "fixed":
                    # URDF mimic is accepted only if its source is observed.
                    source = mimic.attrib["joint"]
                    if source not in raw_map:
                        raise ValueError(f"unobserved mimic source: {source}")
                    mapping = (raw_map[source],float(mimic.get("multiplier","1")),float(mimic.get("offset","0")))
                elif kind != "fixed":
                    if name not in raw_map:
                        raise ValueError(f"unobserved movable joint in required chain: {name}")
                    mapping = (raw_map[name],1.,0.)
                else:
                    mapping = None
                ji = len(self.nodes)
                li = ji+1
                self.nodes += [("joint",name),("link",child)]
                self.parents += [parent,ji]
                self.attrs += [[0,1,int(kind=="fixed"),int(kind in ("revolute","continuous")),
                                int(kind=="prismatic"),*axis.tolist(),low,high,int(has_limit)],
                               [1,0,0,0,0,0,0,0,0,0,0]]
                self.joints.append((parent,ji,li,kind,urdf_origin(j.find("origin")),axis,mapping))
                self.link_indices[child] = li
                self.joint_indices[name] = ji
                remaining.remove(child)
        commands = s["action_to_node"]
        if len(commands) != 23 or commands[:3] != [None]*3:
            raise ValueError("explicit 23-channel native action mapping required")
        lookup = {f"{kind}:{name}": i for i,(kind,name) in enumerate(self.nodes)}
        self.action_to_node = [-1 if n is None else lookup[n] for n in commands]
        for key, c in s["cameras"].items():
            if c["link"] not in self.link_indices:
                raise ValueError(f"unknown camera parent: {key}")
            rigid(c["link_from_optical"], f"{key} mount")
            rigid(c["recorded_camera_from_optical"], f"{key} recorded convention")
            if c["recorded_direction"] not in ("base_from_camera","camera_from_base") or c["quaternion_order"] not in ("xyzw","wxyz"):
                raise ValueError(f"unverified pose convention: {key}")

    def model_spec(self):
        return dict(parents=self.parents, node_attrs=self.attrs,
                    action_to_node=self.action_to_node, dynamic_dim=2,
                    width=128,heads=4,tree_layers=2)

    def fk(self, raw):
        q = finite(raw,(61,),"raw proprio")
        pose = np.repeat(np.eye(4)[None],len(self.nodes),axis=0)
        dynamic = np.zeros((len(self.nodes),2),np.float32)
        dynamic[:,1] = 1
        for parent,ji,li,kind,origin,axis,mapping in self.joints:
            value = 0. if mapping is None else q[mapping[0]]*mapping[1]+mapping[2]
            pose[ji] = pose[parent] @ origin
            motion = (transform(axis_rotation(axis,value),np.zeros(3))
                      if kind in ("revolute","continuous") else
                      transform(np.eye(3),axis*value) if kind == "prismatic" else np.eye(4))
            pose[li] = pose[ji] @ motion
            dynamic[ji,0] = value
        return pose.astype(np.float32),dynamic

    def sample(self, metadata, traces, body_valid):
        """Build per-sample data before native VLM tokenization.

        traces: exact view-name -> (raw_hw, augmented_hw, raw_from_augmented, domains).
        Training requires recorded robot2cam_pose for cross-check. Serving
        uses the identical FK + asset mounts, with raw observation q.
        """
        pose,dynamic = self.fk(metadata["raw_state"])
        training = metadata["source"] == "training"
        if not training and metadata["source"] != "inference":
            raise ValueError("geometry source must be training/inference")
        if set(traces) != set(CAMERA_KEYS):
            raise ValueError("missing actual image traces")
        views, checks = {}, {}
        for key,c in self.spec["cameras"].items():
            hw,aug_hw,inv,domains = traces[key]
            hw = tuple(hw)
            # Exact calibrated resolution only; no assumed scaling.
            cal = c["intrinsics_by_hw"].get(f"{hw[0]}x{hw[1]}")
            if cal is None:
                raise ValueError(f"missing actual-resolution intrinsic: {key} {hw}")
            k = finite(cal,(3,3),f"{key} intrinsic")
            expected = rigid(pose[self.link_indices[c["link"]]].astype(np.float64)
                             @ rigid(c["link_from_optical"],"camera mount"),f"{key} FK pose")
            if training:
                rec = pose7_to_base_optical(metadata["recorded_poses"][key],
                    c["recorded_direction"],c["quaternion_order"],c["recorded_camera_from_optical"])
                m, deg = compare_pose(rec,expected)
                checks[key] = [m,deg]
                if m > self.spec["pose_tolerance_m"] or deg > self.spec["pose_tolerance_deg"]:
                    raise ValueError(f"recorded pose/FK mismatch {key}: {m:.6f}m {deg:.4f}deg")
            # Use the same FK camera pose on both paths after verifying the
            # recorded reference (never use future or privileged object data).
            views[key] = CameraView(hw,aug_hw,k,expected,inv,domains)
        return dict(pose=pose,dynamic=dynamic,body_valid=bool(body_valid),
                    views=views,recorded_fk_errors=checks)


def training_metadata(row):
    return dict(source="training", raw_state=finite(row[RAW_STATE],(61,),RAW_STATE).astype(np.float32),
                recorded_poses={k:finite(row[v],(7,),v).astype(np.float32)
                                for k,v in CAMERA_KEYS.items()})


def resize_inverse(input_hw, output_hw):
    h,w = input_hw
    oh,ow = output_hw
    if min(h,w,oh,ow) <= 0:
        raise ValueError("invalid resize")
    sx,sy = w/ow,h/oh
    return np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])


def wrapper_resize_inverse(hw,target_hw):
    h,w = hw
    th,tw = target_hw
    scale = min(th/h,tw/w)
    nh,nw = int(h*scale),int(w*scale)
    left,top = (tw-nw)//2,(th-nh)//2
    return resize_inverse(hw,(nh,nw)) @ np.array([[1,0,-left],[0,1,-top],[0,0,1.]])


def pack_samples(samples, grids, input_ids, attention_mask, image_token_id, merge_size, image_order):
    import torch
    if not samples or set(image_order) != set(CAMERA_KEYS) or len(image_order)!=3:
        raise ValueError("expected three camera views per decision")
    im = np.asarray(input_ids.cpu()) == int(image_token_id)
    attn = np.asarray(attention_mask.cpu()) == 1
    rays = pack_image_rays([[s["views"][k] for k in image_order] for s in samples],
                           np.asarray(grids.cpu()),im,attn,merge_size)
    # A real sample with no valid camera ray is an input failure, not an
    # implicit no-op. body_valid false is permitted only for native dropout.
    if not rays["ray_valid"].any(axis=1).all():
        raise ValueError("no calibrated visual rays in real sample")
    geometry = {k:torch.from_numpy(np.stack([s[k] for s in samples]))
                for k in ("pose","dynamic","body_valid")}
    geometry.update({k:torch.from_numpy(v) for k,v in rays.items()})
    return geometry


def load_reference(reference):
    """A checkpoint/plan refers to an immutable reviewed manifest, not env defaults."""
    if not isinstance(reference,dict) or set(reference) != {"path","sha256"}:
        raise ValueError("geometry reference requires manifest path and SHA256")
    p = Path(reference["path"])
    if not p.is_absolute() or not p.is_file():
        raise ValueError("verified geometry manifest must exist at its absolute path")
    if hashlib.sha256(p.read_bytes()).hexdigest() != reference["sha256"]:
        raise ValueError("geometry manifest hash mismatch")
    provider = R1ProGeometry(p)
    verify_intrinsic_evidence(provider)
    return provider


def dataset_geometry_enabled():
    import os
    return os.environ.get("R1PRO_GEOMETRY_DATASET") == "verified-v1"


def assert_raw_state_groups(states, metadata):
    """Exact association with the same raw observation, not normalized state."""
    slices = {"base_qvel":(0,3),"left_arm":(3,10),"left_gripper":(24,26),
              "right_arm":(28,35),"right_gripper":(49,51),"torso":(53,57)}
    raw = finite(metadata["raw_state"],(61,),"raw state").astype(np.float32)
    for key,(a,b) in slices.items():
        val = np.asarray(states[key])
        if val.shape != (1,b-a) or not np.array_equal(val[0].astype(np.float32),raw[a:b]):
            raise ValueError(f"raw observation/state group mismatch: {key}")


def qwen_parameters(processor, reference):
    """Pin installed image processor code and use actual native patch/merge settings."""
    import inspect
    import importlib.metadata
    ip = processor.image_processor
    spec = reference.spec["qwen"]
    actual = dict(transformers_version=importlib.metadata.version("transformers"),
        image_processor_class=type(ip).__name__,
        image_processor_module=type(ip).__module__,
        image_processor_sha256=hashlib.sha256(Path(inspect.getfile(type(ip))).read_bytes()).hexdigest(),
        patch_size=int(ip.patch_size),merge_size=int(ip.merge_size),
        image_token_id=int(processor.tokenizer.convert_tokens_to_ids(processor.image_token)))
    for key,value in actual.items():
        if spec.get(key) != value:
            raise ValueError(f"unverified installed Qwen processor field {key}: {value!r}")
    if spec.get("layout") != "single-frame-resize-only-merged-row-major":
        raise ValueError("Qwen resize and merge ordering must be verified")
    if any(getattr(ip,key,False) for key in ("do_center_crop","do_random_crop","do_pad")):
        raise ValueError("untracked Qwen image crop/pad")
    return actual


def inference_metadata(raw, original_hw, wrapper_hw):
    raw = finite(raw,(61,),"inference raw proprio").astype(np.float32)
    if set(original_hw) != set(CAMERA_KEYS):
        raise ValueError("missing native camera observation")
    return dict(source="inference",raw_state=raw,
                previous={k:(tuple(hw),wrapper_resize_inverse(hw,wrapper_hw))
                          for k,hw in original_hw.items()})


def select_observations(batch, indices):
    """Select nested native modalities plus geometry metadata by batch index."""
    if isinstance(batch,dict):
        return {k:select_observations(v,indices) for k,v in batch.items()}
    if isinstance(batch,list):
        return [batch[int(i)] for i in indices]
    return batch[indices]


def attach_fresh_adapter(model, reference):
    """Called after the native generic checkpoint has loaded without mismatches."""
    import torch
    from gr00t.model.gr00t_n1d7.kinematic_spatial_residual import KinematicSpatialResidual
    geometry = load_reference(reference)
    if model.action_head.kinematic_spatial is not None:
        raise ValueError("fresh adapter cannot replace an existing adapter")
    config = geometry.model_spec()
    with torch.no_grad():
        adapter = KinematicSpatialResidual(visual_dim=model.config.backbone_embedding_dim,
                                            hidden_dim=model.config.hidden_size,**config)
        # Keep parameters in the same precision/device as the native expert.
        parameter = next(model.action_head.parameters())
        adapter.to(device=parameter.device,dtype=parameter.dtype)
        adapter.reset_fresh_adapter()
    adapter.requires_grad_(True)
    model.action_head.kinematic_spatial = adapter
    model.config.kinematic_spatial_config = config
    model.config.kinematic_geometry_spec = reference
    if hasattr(model.action_head,"config"):
        model.action_head.config.kinematic_spatial_config = config
    return geometry


def batch_evidence(batch, image_order, merge_size):
    """Per-camera counts from actual collated input, not an estimated square grid."""
    batch = batch["inputs"] if "inputs" in batch else batch
    geom = batch["kinematic_geometry"]
    grids = batch["image_grid_thw"].detach().cpu().numpy()
    mask = batch["kinematic_image_mask"].detach().cpu().numpy()
    valid = geom["ray_valid"].detach().cpu().numpy()
    if len(grids) != len(mask)*len(image_order):
        raise ValueError("real geometry evidence grid count mismatch")
    output = []
    for i,row in enumerate(mask):
        positions = np.flatnonzero(row)
        counts = []
        start = 0
        for j,key in enumerate(image_order):
            t,h,w = map(int,grids[i*len(image_order)+j])
            n = t*h*w//(merge_size*merge_size)
            loc = positions[start:start+n]
            start += n
            count = int(valid[i,loc].sum())
            if count == 0:
                raise ValueError(f"no valid image rays for {key}")
            counts.append(dict(view=key,image_grid_thw=[t,h,w],image_tokens=n,valid_rays=count))
        if start != len(positions) or (valid[i]&~row).any():
            raise ValueError("geometry evidence does not align with native image tokens")
        output.append(dict(views=counts,body_valid=bool(geom["body_valid"][i])))
    return output


def verify_usd_mounts(provider):
    """Run on the real simulation machine, not on a guessed USD substitute.

    Gf uses row-vector matrices; convert to column-vector SE(3). Camera
    local coordinates use -Z forward and +Y up, optical +Z forward/+Y down.
    The USD file is already SHA-pinned by the provider. Composed link and
    camera prims must refer to the same actual robot asset.
    """
    from pxr import Usd, UsdGeom
    usd = _asset(provider.path.parent,provider.spec["usd"])
    stage = Usd.Stage.Open(str(usd))
    if stage is None:
        raise ValueError("cannot open actual R1Pro USD asset")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    meters = float(UsdGeom.GetStageMetersPerUnit(stage))
    report = {}
    for key,c in provider.spec["cameras"].items():
        lp = stage.GetPrimAtPath(c["usd_link_prim"])
        cp = stage.GetPrimAtPath(c["usd_camera_prim"])
        if not lp.IsValid() or not cp.IsValid() or not cp.IsA(UsdGeom.Camera):
            raise ValueError(f"actual USD camera/link prim not found: {key}")
        if not cp.GetPath().HasPrefix(lp.GetPath()):
            raise ValueError(f"USD camera is not mounted under declared link: {key}")
        world_from_link = np.array(cache.GetLocalToWorldTransform(lp),dtype=np.float64).T
        world_from_camera = np.array(cache.GetLocalToWorldTransform(cp),dtype=np.float64).T
        relative = np.linalg.inv(world_from_link) @ world_from_camera
        relative[:3,3] *= meters
        optical = np.diag([1.,-1.,-1.,1.])
        computed = rigid(relative@optical,f"{key} USD optical mount")
        expected = rigid(c["link_from_optical"],f"{key} declared mount")
        m,deg = compare_pose(computed,expected)
        if m > 1e-4 or deg > .02:
            raise ValueError(f"USD mount mismatch {key}: {m:.6g}m {deg:.6g}deg")
        camera = UsdGeom.Camera(cp)
        report[key] = dict(usd_link_prim=str(lp.GetPath()),usd_camera_prim=str(cp.GetPath()),
            stage_meters_per_unit=meters,link_from_optical=computed.tolist(),
            focal_length=camera.GetFocalLengthAttr().Get(),
            horizontal_aperture=camera.GetHorizontalApertureAttr().Get(),
            vertical_aperture=camera.GetVerticalApertureAttr().Get(),
            horizontal_aperture_offset=camera.GetHorizontalApertureOffsetAttr().Get(),
            vertical_aperture_offset=camera.GetVerticalApertureOffsetAttr().Get(),
            translation_error_m=m,rotation_error_deg=deg)
    return report


def verify_recorded_conventions(provider, metadata_rows):
    """Disambiguate pose direction/order/optical axes against actual FK.

    Require multiple distinct real configurations. Candidate optical axes
    are the declared optical basis and the two standard camera conventions.
    Reject ambiguity instead of choosing the lowest error blindly.
    """
    if len(metadata_rows) < 3:
        raise ValueError("need >=3 real state/pose rows for convention verification")
    raw = np.stack([r["raw_state"] for r in metadata_rows])
    if np.unique(raw,axis=0).shape[0] < 3:
        raise ValueError("pose convention rows must have distinct states")
    fk = [provider.fk(r["raw_state"])[0] for r in metadata_rows]
    results = {}
    for key,c in provider.spec["cameras"].items():
        expected = [p[provider.link_indices[c["link"]]].astype(np.float64)
                    @ np.asarray(c["link_from_optical"]) for p in fk]
        declared = np.asarray(c["recorded_camera_from_optical"],dtype=np.float64)
        axes = [np.eye(4),np.diag([1.,-1.,-1.,1.])]
        if not any(np.allclose(declared,a) for a in axes):
            axes.append(declared)
        trials = []
        for direction in ("base_from_camera","camera_from_base"):
            for order in ("xyzw","wxyz"):
                for i,a in enumerate(axes):
                    errors = [compare_pose(pose7_to_base_optical(row["recorded_poses"][key],
                                       direction,order,a), exp)
                              for row,exp in zip(metadata_rows,expected)]
                    m,deg = np.max(errors,axis=0)
                    trials.append(dict(direction=direction,quaternion_order=order,
                        camera_from_optical=a.tolist(),max_translation_m=float(m),
                        max_rotation_deg=float(deg),passed=bool(m<=provider.spec["pose_tolerance_m"]
                                                            and deg<=provider.spec["pose_tolerance_deg"])))
        passing = [x for x in trials if x["passed"]]
        if len(passing)!=1:
            raise ValueError(f"recorded pose convention ambiguous/unverified for {key}: {trials}")
        winner=passing[0]
        if (winner["direction"] != c["recorded_direction"] or
                winner["quaternion_order"] != c["quaternion_order"] or
                not np.allclose(winner["camera_from_optical"],declared)):
            raise ValueError(f"declared recorded convention differs from real evidence: {key}: {winner}")
        results[key] = dict(verified=winner,candidates=trials)
    return results


def verify_intrinsic_evidence(provider):
    """Compare the manifest with exported actual camera calibration.

    The evidence file is captured from real sensor calibration (or documented
    recording-resolution transform), never CAMERA_EXTRINSICS. Its hash is
    bound to the geometry manifest and therefore to both model and processor.
    """
    record = provider.spec["evidence"]["camera_intrinsics"]
    if not isinstance(record,dict):
        raise ValueError("intrinsics need a hash-pinned actual calibration export")
    path = _asset(provider.path.parent,record)
    measured = json.loads(path.read_text())
    if set(measured["cameras"]) != set(CAMERA_KEYS):
        raise ValueError("actual calibration export must include all three views")
    report = {}
    for key,c in provider.spec["cameras"].items():
        report[key] = {}
        for hw,matrix in c["intrinsics_by_hw"].items():
            entry = measured["cameras"][key][hw]
            if not entry.get("source") or not entry.get("resolution_evidence"):
                raise ValueError(f"missing intrinsic measurement provenance {key} {hw}")
            actual = finite(entry["intrinsic"],(3,3),f"{key} measured intrinsic")
            declared = finite(matrix,(3,3),f"{key} configured intrinsic")
            if not np.allclose(actual,declared,rtol=1e-7,atol=1e-5):
                raise ValueError(f"actual-resolution calibration mismatch: {key} {hw}")
            report[key][hw] = dict(intrinsic=actual.tolist(),source=entry["source"],
                                   resolution_evidence=entry["resolution_evidence"])
    return report
