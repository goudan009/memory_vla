"""Opt-in diagnostic-only target instance sidecar, never a policy input.

Run only with the reserved engineering job note and the bound V0.1 service.
No render, physics step, source replacement, or RGB transformation to
manufacture alignment. A sensor RGB must exactly match the wire fingerprint.
"""
import hashlib
import json
from pathlib import Path
import re
import numpy as np

NOTE = "TARGET_MASK_PILOT_V1"
MAX_SAMPLES = 10
BAG = "popcorn_bag_73"

def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().contiguous().numpy()
    return np.asarray(value)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def rgb_match(rgb, field):
    rgb = array(rgb)
    # The pinned evaluator may discard alpha or add the singleton batch.
    # Only exact source pixels may match; never resize or interpolate.
    if rgb.ndim != 3 or rgb.shape[-1] not in (3,4):
        return False
    for pixels in (rgb, rgb[..., :3]):
        for candidate in (pixels, pixels[None]):
            if (list(candidate.shape)==field["shape"]
                    and candidate.dtype.str==field["dtype"]
                    and sha(np.ascontiguousarray(candidate).tobytes())==field["sha256"]):
                return True
    return False

def target_mask(seg, labels, target):
    seg = array(seg)
    if seg.ndim==3 and seg.shape[-1]==1:
        seg=seg[...,0]
    if seg.ndim!=2 or seg.size==0 or seg.dtype.kind not in "ui":
        raise ValueError("invalid instance segmentation")
    if not isinstance(labels,dict):
        raise ValueError("instance ID mapping unavailable")
    # OG seg_instance maps ID -> object name (not semantic class).
    ids = {int(k): str(v) for k,v in labels.items()}
    if not set(map(int,np.unique(seg))) <= set(ids):
        raise ValueError("instance map does not cover segmentation values")
    matches = [i for i,name in ids.items() if name==target]
    return np.isin(seg,matches),matches

class DiagnosticMaskUnavailable(RuntimeError):
    """Optional instance evidence is not ready for this rendered frame."""


class _InstanceSensorReader:
    """Read attached diagnostic buffers without touching the policy get_obs.

    Pinned OmniGibson VisionSensor (a8247a8) separates the annotator backend
    from its active modality set. Attach only the diagnostic annotators,
    never add modalities to the policy's observation space. Read via the
    native preprocessing/remapping path with a scoped modality set.
    """
    def __init__(self, sensor, *, capture_geometry=False):
        self.sensor = sensor
        self.attached = []
        self.closed = False
        required = ("seg_semantic", "seg_instance")
        if (not isinstance(getattr(sensor, "_modalities", None), set)
                or not isinstance(getattr(sensor, "_annotators", None), dict)
                or not all(callable(getattr(sensor, name, None)) for name in
                           ("_add_modality_to_backend", "_remove_modality_from_backend", "_get_obs"))):
            raise DiagnosticMaskUnavailable("unsupported native sensor backend")
        try:
            for mode in required:
                if sensor._annotators.get(mode) is None:
                    self.attached.append(mode)
                    sensor._add_modality_to_backend(mode)
        except Exception:
            self.close()
            raise
        self.geometry_attach_error=None
        if capture_geometry and sensor._annotators.get("camera_params") is None:
            try:
                sensor._add_modality_to_backend("camera_params")
                self.attached.append("camera_params")
            except Exception as error:
                self.geometry_attach_error=type(error).__name__

    def camera_evidence(self, rgb_shape):
        # camera_parameters / intrinsic_matrix may invoke extra renders when
        # the annotator is absent. Never call those properties at pack time.
        # Raw matrices are candidates until convention and reprojection are
        # independently certified. No camera coordinates enter policy input.
        try:
            annotator=self.sensor._annotators.get("camera_params")
            if annotator is None:
                return dict(status="unavailable",reason=self.geometry_attach_error or "annotator_absent")
            raw=annotator.get_data()
            resolution=array(raw["renderProductResolution"]).reshape(-1)
            if resolution.shape!=(2,) or not np.array_equal(resolution,[rgb_shape[1],rgb_shape[0]]):
                raise ValueError("camera resolution differs from RGB")
            projection=array(raw["cameraProjection"]).astype(float).reshape(4,4)
            view=array(raw["cameraViewTransform"]).astype(float).reshape(4,4)
            scale=float(array(raw["metersPerSceneUnit"]).item())
            if not np.isfinite(projection).all() or not np.isfinite(view).all() or not np.isfinite(scale) or scale<=0:
                raise ValueError("invalid camera parameters")
            if np.linalg.matrix_rank(view)<4 or np.linalg.matrix_rank(projection)<4:
                raise ValueError("degenerate camera matrices")
            return dict(status="captured_unverified",source="native_camera_params_annotator",
                camera_model=str(raw.get("cameraModel","unknown"))[:80],
                projection=projection.tolist(),view_transform=view.tolist(),
                resolution_wh=resolution.astype(int).tolist(),meters_per_scene_unit=scale,
                note="raw native matrix layout; independent reprojection required")
        except Exception as error:
            return dict(status="unavailable",reason=type(error).__name__+":"+str(error)[:120])

    def read(self):
        if self.closed:
            raise DiagnosticMaskUnavailable("diagnostic reader closed")
        sensor = self.sensor
        original = sensor._modalities
        try:
            # This runs synchronously at the existing pack boundary. No
            # extra render/physics step or policy observation/noise sampling.
            sensor._modalities = {"rgb", "seg_semantic", "seg_instance"}
            try:
                obs, info = sensor._get_obs()
            except Exception as error:
                raise DiagnosticMaskUnavailable(
                    f"diagnostic sensor {sensor.name}: {type(error).__name__}: {error}") from error
        finally:
            sensor._modalities = original
        if any(k not in obs or array(obs[k]).size == 0 for k in ("rgb", "seg_semantic", "seg_instance")):
            raise DiagnosticMaskUnavailable(f"empty diagnostic frame: {sensor.name}")
        return obs, info

    def close(self):
        self.closed = True
        for mode in reversed(self.attached):
            # Do not detach an annotator now owned by a native policy modality.
            if mode not in self.sensor.modalities:
                try:
                    self.sensor._remove_modality_from_backend(mode)
                except Exception as error:
                    print("NATIVE_TARGET_MASK_DETACH_UNAVAILABLE " + type(error).__name__, flush=True)
        self.attached.clear()


def _readers(robot, *, capture_geometry=False):
    from omnigibson.sensors import VisionSensor
    sensors = [s for s in robot.sensors.values()
               if isinstance(s, VisionSensor) and "rgb" in s.modalities]
    if len(sensors) != 3:
        raise ValueError("expected three native RGB sensors")
    readers = []
    try:
        for sensor in sensors:
            readers.append(_InstanceSensorReader(sensor,capture_geometry=capture_geometry))
    except Exception:
        for reader in reversed(readers):
            reader.close()
        raise
    return readers


class TargetMaskCapture:
    def __init__(self, robot, predicates, output):
        obj = predicates.objects["bag"]
        if obj.name != BAG:
            raise ValueError("unexpected Task40 object identity")
        self.target = obj.name
        self.output = Path(output) / "target_mask_sidecars"
        self.output.mkdir(exist_ok=False)
        self.count = 0
        self.readers = _readers(robot)

    def close(self):
        for reader in reversed(self.readers):
            reader.close()
        self.readers.clear()

    def capture(self, request):
        if self.count>=MAX_SAMPLES:
            raise ValueError("target mask capture budget exceeded")
        rid=request["request_id"]
        if not re.fullmatch(r"[0-9a-f]{64}",rid):
            raise ValueError("invalid request id")
        fields={k:v for k,v in request["fields"].items() if k.endswith("::rgb")}
        if len(fields)!=3:
            raise ValueError("expected three actual wire RGB fields")
        records=[]
        arrays={}
        for reader in self.readers:
            # Read the same rendered sensor buffers immediately at pack.
            # The exact RGB hash is independently verified below.
            sensor=reader.sensor
            obs,info=reader.read()
            rgb=array(obs["rgb"])
            keys=[k for k,v in fields.items() if rgb_match(rgb,v)]
            if len(keys)!=1 or keys[0] in arrays:
                raise ValueError("cannot uniquely bind segmentation to wire RGB")
            key=keys[0]
            mask,ids=target_mask(obs["seg_instance"],info["seg_instance"],self.target)
            if mask.shape!=rgb.shape[:2]:
                raise ValueError("segmentation/RGB resolution mismatch")
            arrays[key]=mask
            records.append(dict(wire_key=key,sensor=sensor.name,
                rgb_fingerprint=fields[key],target_ids=ids,
                target_pixels=int(mask.sum())))
        if set(arrays)!=set(fields):
            raise ValueError("incomplete camera binding")
        path=self.output/(rid+".npz")
        with path.open("xb") as f:
            np.savez_compressed(f,**arrays)
        receipt=dict(request=request,target=self.target,cameras=records,
                     masks_sha256=sha(path.read_bytes()))
        with (self.output/(rid+".json")).open("x") as f:
            json.dump(receipt,f,allow_nan=False)
        self.count+=1
        return receipt

# Native stage instance evidence: same-render RGB identity, never policy input.
class StageInstanceMasks:
    def __init__(self, robot):
        self.readers = _readers(robot,capture_geometry=True)

    close = TargetMaskCapture.close

    def capture(self,request,stage_id):
        import base64
        import io
        from PIL import Image
        from .task40_predicates import STAGE_IDS,OBJECTS
        index=STAGE_IDS.index(stage_id)
        key=("microwave","microwave","bag","bag","microwave","microwave","microwave","microwave")[index]
        return self.capture_target(request,key,stage_id)

    def capture_candidates(self,request):
        # Full-task execution has no certified per-tick semantic stage.
        # Keep both candidate objects separate; never infer the active target.
        return dict(candidates={key:self.capture_target(request,key,None)
                                for key in ("microwave","bag")})

    def capture_target(self,request,key,stage_id):
        import base64
        import io
        from PIL import Image
        from .task40_predicates import OBJECTS
        target=OBJECTS[key]
        fields={k:v for k,v in request["fields"].items() if k.endswith("::rgb")}
        if len(fields)!=3:raise ValueError("three wire RGB fields required")
        result={}
        for reader in self.readers:
            sensor=reader.sensor
            obs,info=reader.read()
            rgb=array(obs["rgb"])
            keys=[k for k,v in fields.items() if rgb_match(rgb,v)]
            if len(keys)!=1 or keys[0] in result:raise ValueError("ambiguous wire RGB match")
            m,ids=target_mask(obs["seg_instance"],info["seg_instance"],target)
            if m.shape!=rgb.shape[:2] or m.size>4_000_000:raise ValueError("mask shape differs")
            stream=io.BytesIO()
            Image.fromarray(m.astype(np.uint8)*255).save(stream,format="PNG")
            payload=base64.b64encode(stream.getvalue()).decode("ascii")
            if len(payload)>8000:raise ValueError("mask exceeds bounded journal budget")
            result[keys[0]]=dict(shape=list(m.shape),png=payload,pixels=int(m.sum()),rgb_fingerprint=fields[keys[0]],
                camera_geometry=reader.camera_evidence(rgb.shape))
        if set(result)!=set(fields):raise ValueError("incomplete mask evidence")
        return dict(stage_id=stage_id,target=target,target_key=key,cameras=result,region_reference="object_instance")

def aligned_target_metrics(capture,evidence,request):
    """Calculate overlap only on an exact RGB-verified spatial mapping."""
    import base64
    import io
    from PIL import Image
    if not isinstance(evidence,dict):return None
    if "candidates" in evidence:
        candidates={}
        for key,item in evidence["candidates"].items():
            aligned=aligned_target_metrics(capture,item,request)
            if aligned is not None:candidates[key]=aligned
        return dict(candidates=candidates,stage_status="not_certified") if candidates else None
    cameras=evidence.get("cameras",{})
    if len(cameras)!=3:return None
    decoded={}
    for key,entry in cameras.items():
        if entry.get("rgb_fingerprint")!=request["fields"].get(key):return None
        png=entry.get("png")
        if not isinstance(png,str) or len(png)>8000:return None
        with Image.open(io.BytesIO(base64.b64decode(png,validate=True))) as im:
            if im.format!="PNG" or im.mode!="L" or im.width*im.height>4_000_000:return None
            a=np.asarray(im)
            if list(a.shape)!=entry["shape"] or not np.isin(a,[0,255]).all() or int((a>0).sum())!=entry["pixels"]:return None
            decoded[key]=(a>0).astype(np.float32)
    from .native_visual_geometry import token_coverage
    stats=[]
    output_cameras={k:dict(v) for k,v in cameras.items()}
    aligned_count=0
    for cam in capture.get("cameras",[]):
        key=cam.get("wire_key")
        spec=cam.get("verified_rgb_geometry")
        if key not in decoded or (cam.get("raw_grid_aligned") is not True and spec is None):continue
        try:
            processed,grid=token_coverage(decoded[key],spec,cam["rows"],cam["cols"])
        except (ValueError,TypeError,KeyError,ImportError):continue
        aligned_count+=1
        entry=output_cameras[key]
        entry["token_grid_shape"]=[cam["rows"],cam["cols"]]
        entry["token_target_coverage"]=np.round(grid,6).tolist()
        entry["alignment"]="exact_rgb_replayed_geometry" if spec is not None else "exact_rgb_identity"
        stream=io.BytesIO()
        Image.fromarray(processed.astype(np.uint8)*255).save(stream,format="PNG")
        aligned_png=base64.b64encode(stream.getvalue()).decode("ascii")
        if len(aligned_png)<=8000:
            entry["aligned_png"]=aligned_png
            entry["aligned_shape"]=list(processed.shape)
            entry["aligned_pixels"]=int(processed.sum())
        area=float(grid.mean())
        for layer in capture.get("attention",[]):
            w=next((x for x in layer.get("maps",[]) if x["name"]==cam["name"]),None)
            if w is None:continue
            weights=np.asarray(w["weights"],dtype=float)
            if weights.shape!=grid.shape or not np.isfinite(weights).all() or np.any(weights<0):continue
            mass=float(weights.sum())
            inside=float(np.dot(weights,grid))
            valid=mass>0 and area>0
            maxima=np.isclose(weights,weights.max(),rtol=1e-7,atol=1e-12)
            stats.append(dict(camera=cam["name"],layer=layer["layer"],target_area=area,
                target_visible=area>0,camera_mass=mass,target_mass=inside if area>0 else None,
                camera_conditioned_mass=inside/mass if valid else None,
                enrichment=inside/mass/area if valid else None,
                peak_hit=float((grid[maxima]>0).mean()) if valid else None,
                peak_target_fraction=float(grid[maxima].mean()) if valid else None))
    return dict(evidence,cameras=output_cameras,metrics=stats,
        alignment="exact RGB verified per camera",aligned_camera_count=aligned_count)
