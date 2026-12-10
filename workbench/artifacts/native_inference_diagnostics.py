"""Read the optional native inference evidence for the exact terminal episode.

The ordinary L1 and legacy structural-diagnostic contracts are unchanged.
This reader only exposes locally published, bounded, identity-checked samples.
"""
import base64
import math
from pathlib import Path

SCHEMA="native-inference-diagnostics-v1"
MAX_PUBLISHED=16*1024*1024


def _number(x):
    return not isinstance(x,bool) and isinstance(x,(int,float)) and math.isfinite(x)


def _validate_capture(capture):
    if not isinstance(capture,dict):raise ValueError("invalid native capture")
    layers=capture.get("layers",{})
    chunks=capture.get("decoded_action_groups",{})
    if not isinstance(layers,dict) or len(layers)>256 or not isinstance(chunks,dict) or len(chunks)>16:
        raise ValueError("native layer budget exceeded")
    for values in (layers,chunks):
        for name,stats in values.items():
            if not isinstance(name,str) or len(name)>160 or not isinstance(stats,dict):
                raise ValueError("invalid native layer")
            if not _number(stats.get("rms")) or not _number(stats.get("max_abs")) or min(stats["rms"],stats["max_abs"])<0:
                raise ValueError("nonfinite layer statistics")
    value_count=0
    for stats in chunks.values():
        if "values" not in stats:continue
        values,shape=stats["values"],stats.get("shape")
        if (not isinstance(values,list) or not isinstance(shape,list) or not shape
                or any(type(x) is not int or x<1 for x in shape)
                or len(values)!=math.prod(shape) or len(values)>2048
                or any(not _number(x) for x in values)):
            raise ValueError("invalid decoded physical action values")
        value_count+=len(values)
    if value_count>4096:raise ValueError("decoded action payload exceeds budget")
    cameras={}
    for cam in capture.get("cameras",[]):
        if len(cameras)>=3 or cam["name"] in cameras or not isinstance(cam["name"],str) or len(cam["name"])>220:
            raise ValueError("invalid camera identity")
        rows,cols=cam["rows"],cam["cols"]
        if type(rows) is not int or type(cols) is not int or min(rows,cols)<1 or rows*cols>2048:
            raise ValueError("invalid native camera grid")
        thumb=cam.get("thumbnail")
        if thumb is not None:
            if not isinstance(thumb,str) or len(thumb)>16000:
                raise ValueError("oversized thumbnail")
            raw=base64.b64decode(thumb,validate=True)
            if len(raw)>12000 or not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9"):
                raise ValueError("invalid processed JPEG")
        cameras[cam["name"]]=rows*cols
    sensitivity=capture.get("action_sensitivity")
    if sensitivity is not None:
        from benchmarks.b1k2026.evaluation.action_sensitivity import validate_result
        validate_result(sensitivity)
    attention=capture.get("attention",[])
    if not isinstance(attention,list) or len(attention)>9:
        raise ValueError("native attention layer budget exceeded")
    for layer in attention:
        if not isinstance(layer.get("layer"),str) or not _number(layer.get("context_max_error")):
            raise ValueError("unverified native attention")
        maps=layer.get("maps",[])
        if len(maps)!=len(cameras) or {m["name"] for m in maps}!=set(cameras):
            raise ValueError("camera mapping differs")
        for m in maps:
            w=m.get("weights")
            if (not isinstance(w,list) or len(w)!=cameras[m["name"]]
                    or any(not _number(v) or v<0 for v in w)
                    or not _number(m.get("mass")) or abs(sum(w)-m["mass"])>.003):
                raise ValueError("invalid attention weights")
        if sum(m["mass"] for m in maps)>1.01:raise ValueError("attention probability mass exceeds one")


def attach(data,directory,row,terminal):
    from .episode_diagnostics import _file,_json,_safe_name,SHA
    if not data.get("available"):return data
    directory=Path(directory)
    try:
        job=_json(_file(directory,"job.json",4*1024*1024))
        configuration=job.get("native_diagnostics")
        data["native_capture_configuration"]=configuration or False
        if not configuration:
            data["native_capture_status"]="本次评估未开启原生诊断采样"
            return data
        stride,cap=configuration["stride"],configuration["max_samples"]
        if type(stride) is not int or stride<1 or type(cap) is not int or not 1<=cap<=32:
            raise ValueError("invalid frozen native sampling configuration")
        identity=data["identity"]
        if row.get("unit_id"):
            binding=terminal(directory,row)
            if not binding:return data
            trace,stem,_=binding
            parent=trace.parent.parent
            expected=dict(kind="stage",unit_id=row["unit_id"],attempt_index=row.get("attempt_index",1),
                          trace_sha256=identity["trace_sha256"],checkpoint_sha256=job["checkpoint_sha256"])
        else:
            rel=Path(identity["key"][len("native:"):])
            native=_file(directory,rel,4*1024*1024)
            parent=native.parent.parent;stem=_safe_name(native.stem)
            expected=dict(kind="full",instance_id=identity["instance_id"],rollout_id=identity["rollout_id"],
                          result_sha256=identity["result_sha256"],motion_sha256=identity.get("motion_sha256"),
                          checkpoint_sha256=job["checkpoint_sha256"])
        path=_file(parent,Path("diagnostics/native")/(stem+".json"),MAX_PUBLISHED,optional=True)
        if path is None:
            data["native_capture_status"]="已配置采样，暂无可核验的发布数据"
            return data
        artifact=_json(path)
        if artifact.get("schema")!=SCHEMA or artifact.get("identity")!=expected or artifact.get("configuration")!=configuration:
            raise ValueError("native diagnostic terminal identity mismatch")
        samples=artifact["samples"]
        requested=artifact.get("requested")
        steps=data["summary"]["control_steps"]
        if type(requested) is not int or not 0<=len(samples)<=requested<=cap:
            raise ValueError("native sample count mismatch")
        previous=-1
        for sample in samples:
            tick=sample["control_tick"]
            if type(tick) is not int or not previous<tick<steps or tick%stride or tick//stride>=cap:
                raise ValueError("native diagnostic tick mismatch")
            previous=tick
            if any(not isinstance(sample.get(k),str) or not SHA.fullmatch(sample[k]) for k in ("request_id","observation_sha256")):
                raise ValueError("native sample fingerprint missing")
            _validate_capture(sample["capture"])
        data["native_capture"]=artifact
        data["native_capture_status"]="已发布" if samples else "无匹配的实际推理采样"
    except (ValueError,OSError,KeyError,TypeError,OverflowError) as exc:
        data["native_capture_status"]="诊断数据未通过身份或完整性核验"
        data["native_capture_error"]=type(exc).__name__+": "+str(exc)[:240]
    return data
