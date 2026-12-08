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
    if seg.ndim!=2 or seg.dtype.kind not in "ui":
        raise ValueError("invalid instance segmentation")
    if not isinstance(labels,dict):
        raise ValueError("instance ID mapping unavailable")
    # OG seg_instance maps ID -> object name (not semantic class).
    ids = {int(k): str(v) for k,v in labels.items()}
    if not set(map(int,np.unique(seg))) <= set(ids):
        raise ValueError("instance map does not cover segmentation values")
    matches = [i for i,name in ids.items() if name==target]
    return np.isin(seg,matches),matches

class TargetMaskCapture:
    def __init__(self, robot, predicates, output):
        from omnigibson.sensors import VisionSensor
        obj=predicates.objects["bag"]
        if obj.name!=BAG:
            raise ValueError("unexpected Task40 object identity")
        self.target=obj.name
        self.sensors=[s for s in robot.sensors.values() if isinstance(s,VisionSensor) and "rgb" in s.modalities]
        if len(self.sensors)!=3:
            raise ValueError("expected three RGB camera sensors")
        self.output=Path(output)/"target_mask_sidecars"
        self.output.mkdir(exist_ok=False)
        self.count=0
        self.originals=[]
        try:
            for sensor in self.sensors:
                original=sensor.get_obs
                existing=set(sensor.modalities)
                self.originals.append((sensor,original,existing))
                for mode in ("seg_semantic","seg_instance"):
                    if mode not in sensor.modalities:
                        sensor.add_modality(mode)
                # Suppress newly added modalities at the robot observation
                # boundary. The native policy sees precisely its old fields.
                def filtered(original=original,existing=existing):
                    obs,info=original()
                    return ({k:v for k,v in obs.items() if k in existing},
                            {k:v for k,v in info.items() if k in existing})
                sensor.get_obs=filtered
        except Exception:
            self.close()
            raise
    def close(self):
        for sensor,original,existing in reversed(self.originals):
            sensor.get_obs=original
            for mode in ("seg_instance","seg_semantic"):
                if mode not in existing and mode in sensor.modalities:
                    sensor.remove_modality(mode)
        self.originals.clear()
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
        for sensor,original,_ in self.originals:
            # Read the same rendered sensor buffers immediately at pack.
            # The exact RGB hash is independently verified below.
            obs,info=original()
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
