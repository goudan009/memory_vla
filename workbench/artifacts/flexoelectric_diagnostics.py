"""Recover flexoelectric readings from the registered native terminal trace.

A missing/unavailable channel is null, never zero. Exact counts and peaks use
all recorded samples; display curves preserve the peak of each channel.
"""
import math
from collections import Counter

SCHEMA = "b1k_flexoelectric_patch_v1"
FINGER_NAMES = tuple(f"{side}_gripper_finger_link{i}" for side in ("left", "right") for i in (1, 2))

def is_finger(path):
    return isinstance(path,str) and path.rsplit("/",1)[-1] in FINGER_NAMES


def recover(records, steps, max_points=1000):
    samples = [r for r in records if r.get("event") in ("restored","step")
               and isinstance(r.get("physical_state"),dict)]
    readings = [(r.get("control_tick"), (r.get("spatial_truth") or {}).get("flexoelectric"))
                for r in samples]
    if not any(isinstance(v,dict) for _,v in readings):
        return None  # Historical episodes have no sensor.
    ticks = [t for t,_ in readings]
    if any(type(t) is not int or not 0 <= t <= steps for t in ticks) or ticks != sorted(set(ticks)):
        raise ValueError("invalid tactile control tick axis")
    paths=set(); unreported=set(); reasons=Counter(); valid_frames=0; present_frames=0
    params=None; dt=None
    for _,v in readings:
        if not isinstance(v,dict):
            reasons["missing sample"]+=1; continue
        present_frames+=1
        if v.get("schema")!=SCHEMA:
            reasons["unknown sensor schema"]+=1; continue
        if v.get("available") is True: valid_frames+=1
        else: reasons[str(v.get("reason","no valid channels"))[:200]]+=1
        if params is None and isinstance(v.get("parameters_si"),dict): params=v["parameters_si"]
        if dt is None and isinstance(v.get("physics_dt_s"),(int,float)): dt=v["physics_dt_s"]
        channels=v.get("channels") or {}
        if isinstance(channels,dict):
            paths.update(p for p in channels if is_finger(p) and len(p)<=512)
        unreported.update(p for p in (v.get("unreported_links") or []) if is_finger(p) and len(p)<=512)
    if len(paths)>256: raise ValueError("unexpected tactile channel count")
    def charge(v,p):
        if not isinstance(v,dict) or v.get("schema")!=SCHEMA: return None
        c=(v.get("channels") or {}).get(p)
        if not isinstance(c,dict) or c.get("available") is not True: return None
        q=c.get("charge_c")
        return float(q)*1e12 if type(q) in (int,float) and math.isfinite(q) and 0<=q<1e100 else None
    n=len(readings)
    indices=set(range(n)) if n<=max_points else {round(i*(n-1)/(max_points-1)) for i in range(max_points)}
    channels=[]; any_positive=[False]*n; any_measured=[False]*n
    for p in sorted(paths):
        q=[charge(v,p) for _,v in readings]
        valid=[i for i,x in enumerate(q) if x is not None]
        positive=[i for i in valid if q[i]>0]
        for i in valid: any_measured[i]=True
        for i in positive: any_positive[i]=True
        peak=max(valid,key=lambda i:q[i]) if valid else None
        chosen=sorted(indices|({peak} if peak is not None else set()))
        channels.append(dict(link=p,valid_samples=len(valid),positive_samples=len(positive),
            zero_samples=len(valid)-len(positive),unknown_samples=n-len(valid),
            peak_charge_pc=q[peak] if peak is not None else None,
            peak_tick=ticks[peak] if peak is not None else None,
            ticks=[ticks[i] for i in chosen],charge_pc=[q[i] for i in chosen]))
    stats=[{k:v for k,v in c.items() if k not in ("ticks","charge_pc")} for c in channels]
    return dict(schema=SCHEMA,summary=dict(recorded_samples=n,present_samples=present_frames,
        available_frames=sum(any_measured),measured_frames=sum(any_measured),
        positive_frames=sum(any_positive),channel_count=len(paths),unavailable_reasons=dict(reasons),
        unreported_links=sorted(unreported),physics_dt_s=dt,parameters_si=params,
        calibration="illustrative_uncalibrated",source="PhysX last physics step",sensor_layout="r1pro_gripper_four_patch_v1"),
        link_summary=stats,channels=channels)
