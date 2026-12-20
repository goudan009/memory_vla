"""Bounded, read-only FlexiTac geometry for the MemoryVLA MCP service."""
import json
import math
from pathlib import Path
import re

from workbench.artifacts.episode_diagnostics import MAX_MANIFEST, _file, _json, _sha


def _full_tactile_binding(parent, native, receipt):
    """Bind a tactile archive to the terminal rollout before any file read."""
    from benchmarks.b1k2026.evaluation.full_task_tactile import SCHEMA as TACTILE_SCHEMA, STRIDE, MAX_BYTES
    identity = dict(instance_id=native["instance_id"], rollout_id=native["rollout_id"])
    steps = native["steps"]
    count = 1 + steps // STRIDE + int(steps > 1 and steps % STRIDE != 0)
    if (not isinstance(receipt,dict) or receipt.get("schema") != TACTILE_SCHEMA
            or receipt.get("identity") != identity or receipt.get("steps") != steps
            or receipt.get("stride") != STRIDE or receipt.get("frames") != count
            or type(receipt.get("available_frames")) is not int
            or not 0 <= receipt["available_frames"] <= count
            or not re.fullmatch(r"diagnostics/full-tactile/[0-9a-f]{32}\.jsonl",receipt.get("relative",""))
            or not re.fullmatch(r"[0-9a-f]{64}",receipt.get("sha256",""))):
        raise ValueError("invalid full-task tactile receipt")
    return _file(parent,receipt["relative"],MAX_BYTES), identity, steps, STRIDE, count


def _tactile_geometry_sample(parent, native, receipt):
    """Read static pad geometry from one recorded frame, not the rollout trace."""
    from benchmarks.b1k2026.evaluation.full_task_tactile import SCHEMA as TACTILE_SCHEMA
    from workbench.artifacts.flexitac_diagnostics import NAMES, SIZE, SCHEMA as PAD_SCHEMA
    path, identity, steps, stride, count = _full_tactile_binding(parent,native,receipt)
    at_most = 128 * 1024
    geometry_keys = ("low_m","pitch_m","row_axis","col_axis","normal_axis",
                     "normal_sign","face_m","reference_local_m","placement",
                     "support_mask_hex","normal_depth_um_hex")
    with path.open("rb") as stream:
        def next_record():
            nonlocal at_most
            if at_most <= 0:
                return None
            line=stream.readline(at_most)
            at_most-=len(line)
            if not line.endswith(b"\n"):
                return None
            value=json.loads(line)
            if not isinstance(value,dict):
                raise ValueError("invalid tactile record")
            return value
        if next_record()!=dict(event="start",schema=TACTILE_SCHEMA,identity=identity,stride=stride):
            raise ValueError("full-task tactile header identity mismatch")
        for idx in range(min(count,8)):
            record=next_record()
            if record is None:
                break
            tick=1 if idx==0 else min(idx*stride,steps)
            if (record.get("event")!="sample" or type(record.get("control_tick")) is not int
                    or record["control_tick"]!=tick):
                raise ValueError("full-task tactile sample tick mismatch")
            frame=(record.get("spatial_truth") or {}).get("flexitac") or {}
            if frame.get("available") is not True:
                continue
            if frame.get("schema")!=PAD_SCHEMA or frame.get("shape")!=[4,12,32] or frame.get("channel_order")!=list(NAMES):
                raise ValueError("invalid full-task tactile sample layout")
            channels=frame.get("channels") or {}
            pads={}
            for name in NAMES:
                pad=channels.get(name) or {}
                g=pad.get("geometry")
                if pad.get("available") is not True or not isinstance(g,dict):
                    continue
                mask,depth=g.get("support_mask_hex"),g.get("normal_depth_um_hex")
                if (not isinstance(mask,str) or not re.fullmatch(r"[0-9a-f]{96}",mask)
                        or not isinstance(depth,str) or not re.fullmatch(r"[0-9a-f]{1536}",depth)):
                    raise ValueError("invalid tactile support mask or depth map")
                supported=int.from_bytes(bytes.fromhex(mask),"little").bit_count()
                if not 0 < supported <= SIZE or supported!=g.get("surface_taxels"):
                    raise ValueError("tactile support count mismatch")
                for key,num in (("low_m",2),("pitch_m",2),("reference_local_m",3)):
                    vec=g.get(key)
                    if (not isinstance(vec,list) or len(vec)!=num
                            or any(type(v) not in (int,float) or not math.isfinite(v) for v in vec)):
                        raise ValueError("invalid tactile geometry coordinate")
                axes=[g.get(key) for key in ("row_axis","col_axis","normal_axis")]
                sign,face=g.get("normal_sign"),g.get("face_m")
                if (any(type(x) is not int for x in axes) or set(axes)!={0,1,2}
                        or type(sign) is not int or sign not in (-1,1)
                        or type(face) not in (int,float) or not math.isfinite(face)
                        or g.get("placement")!="fixed_distal_v2_2mm"
                        or any(p<=0 for p in g["pitch_m"])):
                    raise ValueError("invalid tactile geometry axes or placement")
                pads[name]=dict({key:g[key] for key in geometry_keys},surface_taxels=supported)
            if len(pads)==len(NAMES):
                return dict(available=True,sample_tick=tick,shape=[4,12,32],
                            channel_order=list(NAMES),pads=pads,
                            archive_receipt_sha256=receipt["sha256"],archive_sha_verified=False)
    return dict(available=False,reason="前八帧的有界数据内没有四片几何齐全的采样",
                archive_receipt_sha256=receipt["sha256"],archive_sha_verified=False)


def read_tactile_geometry(directory, row):
    """Resolve a valid native full-task episode, before parsing its tactile prefix."""
    if row.get("valid") is not True or row.get("unit_id"):
        raise ValueError("full-task tactile geometry requires a valid native rollout")
    key=row.get("key","")
    if not isinstance(key,str) or not key.startswith("native:"):
        raise ValueError("missing native result identity")
    rel=Path(key[len("native:"):])
    if not ((len(rel.parts)==2 and rel.parts[0]=="json") or
            (len(rel.parts)==3 and re.fullmatch(r"env[0-9]+",rel.parts[0]) and rel.parts[1]=="json")) or rel.suffix!=".json":
        raise ValueError("invalid full-task result identity")
    result_path=_file(directory,rel,MAX_MANIFEST)
    native=_json(result_path)
    for k in ("instance_id","rollout_id","steps","success"):
        if type(native.get(k)) is not type(row.get(k)) or native.get(k)!=row.get(k):
            raise ValueError("full-task result identity changed")
    if type(native.get("success")) is not bool or any(type(native.get(k)) is not int or native[k]<0 for k in ("instance_id","rollout_id")):
        raise ValueError("invalid full-task result identity types")
    steps=native.get("steps")
    if type(steps) is not int or steps<1:
        raise ValueError("missing valid full-task terminal control steps")
    extra=native.get("workbench") or {}
    if "action_steps" in extra and (type(extra["action_steps"]) is not int or extra["action_steps"]!=steps):
        raise ValueError("full-task terminal control steps differ")
    identity=dict(key=key,instance_id=native.get("instance_id"),rollout_id=native.get("rollout_id"),
                  result_sha256=_sha(result_path))
    receipt=extra.get("full_task_tactile")
    if receipt is None:
        return dict(identity=identity,available=False,reason="本回合未登记触觉归档")
    return dict(identity=identity,**_tactile_geometry_sample(result_path.parent.parent,native,receipt))
