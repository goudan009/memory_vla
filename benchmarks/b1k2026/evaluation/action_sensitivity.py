"""Opt-in bounded single-frame raw-RGB occlusion, not attention attribution.

Only invoked by a newly authorized native diagnostic job. Ordinary evaluation
has no extra forwards. Existing paired_forward restores RNG and temporal
ensemble state, and verifies actual diffusion noise on every condition.
"""
import base64
import io
import math
import numpy as np

SCHEMA="raw-rgb-occlusion-v1"
GROUPS=("base","torso","left_arm","left_gripper","right_arm","right_gripper")

def patches(obs):
    from benchmarks.b1k2026.diagnostics.visual_grounding_pair import array
    from PIL import Image
    keys=sorted(k for k in obs if k.endswith("::rgb"))
    if len(keys)!=3:raise ValueError("expected three native RGB views")
    conditions={"A":obs}
    cameras=[]
    for k in keys:
        src=array(obs[k])
        im=src[0] if src.ndim==4 and src.shape[0]==1 else src
        if im.ndim!=3 or im.shape[-1] not in (3,4) or im.dtype!=np.uint8 or min(im.shape[:2])<3:
            raise ValueError("invalid native RGB")
        h,w=im.shape[:2]
        # Equal-area cells: crop at most two pixels from the right/bottom,
        # but retain exact full-image grid bounds and original pixels.
        ch,cw=h//3,w//3
        y0,x0=(h-ch*3)//2,(w-cw*3)//2
        stream=io.BytesIO();Image.fromarray(im[y0:y0+ch*3,x0:x0+cw*3,:3]).save(stream,format="JPEG",quality=75)
        if len(stream.getvalue())>12000:
            stream=io.BytesIO();Image.fromarray(im[y0:y0+ch*3,x0:x0+cw*3,:3]).save(stream,format="JPEG",quality=50)
        if len(stream.getvalue())>12000:raise ValueError("raw RGB thumbnail budget")
        ids=[]
        for i in range(9):
            y,x=y0+(i//3)*ch,x0+(i%3)*cw
            altered=dict(obs);value=src.copy();dest=value[0] if src.ndim==4 else value
            dest[y:y+ch,x:x+cw,:3]=127
            altered[k]=value
            name=f"p{len(conditions)-1:02d}";conditions[name]=altered;ids.append(name)
        cameras.append(dict(name=k,rows=3,cols=3,width=cw*3,height=ch*3,raw_bounds=[x0,y0,x0+cw*3,y0+ch*3],
            thumbnail=base64.b64encode(stream.getvalue()).decode("ascii"),conditions=ids))
    return conditions,cameras

def probe(wrapper,obs,original):
    from benchmarks.b1k2026.diagnostics.visual_grounding_pair import paired_forward,summarize
    if getattr(wrapper,"control_mode",None)!="temporal_ensemble" or wrapper.policy.model.training:
        raise ValueError("native eval TE required")
    # This mode is bounded by the Workbench to an independent one-episode
    # V0.0/V0.2 service; do not use for a stateful memory policy.
    conditions,cameras=patches(obs)
    rows=paired_forward(wrapper,conditions,42,grid_probe=True,act=original)
    stats=summarize(rows,prefix=8)
    floor={k:stats["A_repeat"][k]["mae"] for k in GROUPS}
    for camera in cameras:
        ids=camera.pop("conditions")
        camera["groups"]={k:[stats[i][k]["mae"] for i in ids] for k in GROUPS}
    result=dict(schema=SCHEMA,status="complete",seed=42,prefix=8,forward_calls=len(rows),repeat_floor=floor,cameras=cameras)
    validate_result(result)
    return result

def validate_result(p):
    if not isinstance(p,dict) or p.get("schema")!=SCHEMA:raise ValueError("invalid sensitivity schema")
    if p.get("status")=="unavailable":
        if not isinstance(p.get("reason"),str) or len(p["reason"])>240:raise ValueError("invalid probe error")
        return
    def number(v):return type(v) in (float,int) and math.isfinite(v) and v>=0
    if p.get("status")!="complete" or p.get("prefix")!=8 or p.get("seed")!=42 or p.get("forward_calls")!=29:
        raise ValueError("invalid sensitivity receipt")
    floor=p["repeat_floor"]
    if set(floor)!=set(GROUPS) or not all(number(v) for v in floor.values()):raise ValueError("invalid repeat floor")
    cameras=p["cameras"]
    if len(cameras)!=3 or len({c["name"] for c in cameras})!=3:raise ValueError("invalid camera list")
    for c in cameras:
        if not isinstance(c["name"],str) or not c["name"].endswith("::rgb") or len(c["name"])>220:raise ValueError("invalid camera")
        if c["rows"]!=3 or c["cols"]!=3 or any(type(c[k]) is not int or not 3<=c[k]<=2048 for k in ("height","width")):raise ValueError("invalid patch dimensions")
        raw=base64.b64decode(c["thumbnail"],validate=True)
        if not 0<len(raw)<=12000 or not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9"):raise ValueError("invalid raw thumbnail")
        if set(c["groups"])!=set(GROUPS) or any(len(v)!=9 or not all(number(x) for x in v) for v in c["groups"].values()):raise ValueError("invalid sensitivity values")
