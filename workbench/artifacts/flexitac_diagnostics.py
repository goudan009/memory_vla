"""Read verified FlexiTac-style frames, preserving individual taxels."""
SCHEMA="b1k_flexitac_taxels_v1"
NAMES=tuple(f"{side}_gripper_finger_link{i}" for side in ("left","right") for i in (1,2))
SIZE=12*32

def recover(records,steps):
    frames=[];valid=0;reasons={}
    stats={name:dict(valid_frames=0,positive_frames=0,peak=0,peak_tick=None,max_active_taxels=0,first_positive_tick=None,geometry=None) for name in NAMES}
    source=None;target_mesh_count=None
    for r in records:
        if r.get("event") not in ("restored","step") or not isinstance(r.get("physical_state"),dict):
            continue
        v=(r.get("spatial_truth") or {}).get("flexitac")
        if not isinstance(v,dict): continue
        t=r.get("control_tick")
        if type(t) is not int or not 0<=t<=steps or (frames and t<=frames[-1]["tick"]):
            raise ValueError("invalid taxel tick sequence")
        if v.get("schema")!=SCHEMA or v.get("shape")!=[4,12,32]:
            raise ValueError("invalid taxel layout")
        source=v.get('source',source);target_mesh_count=v.get('target_mesh_count',target_mesh_count)
        pads=[]
        for name in NAMES:
            c=(v.get("channels") or {}).get(name) or {}
            vals=c.get("values")
            if c.get("available") is True and isinstance(vals,list) and len(vals)==SIZE and all(type(x) is int and 0<=x<=255 for x in vals):
                pads.append(bytes(vals).hex())
                st=stats[name];st['valid_frames']+=1
                active=sum(x>0 for x in vals);peak=max(vals)
                if active:
                    st['positive_frames']+=1
                    if st['first_positive_tick'] is None:st['first_positive_tick']=t
                if peak>st['peak']:st['peak']=peak;st['peak_tick']=t
                st['max_active_taxels']=max(st['max_active_taxels'],active)
                if st['geometry'] is None:st['geometry']=c.get('geometry')
            else:
                pads.append(None)
                reason=str(c.get("reason",v.get("reason","missing or invalid pad")))[:200]
                reasons[reason]=reasons.get(reason,0)+1
        valid+=any(p is not None for p in pads)
        frames.append(dict(tick=t,pads=pads))
    if not frames:return None
    return dict(schema=SCHEMA,shape=[4,12,32],channel_order=list(NAMES),
                encoding="uint8_hex",summary=dict(recorded_samples=len(frames),available_frames=valid,
                unavailable_reasons=reasons,pad_statistics=stats,source=source,target_mesh_count=target_mesh_count),frames=frames)
