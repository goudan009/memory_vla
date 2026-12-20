"""Read verified FlexiTac-style frames, preserving individual taxels."""
import re

SCHEMA="b1k_flexitac_taxels_v1"
NAMES=tuple(f"{side}_gripper_finger_link{i}" for side in ("left","right") for i in (1,2))
SIZE=12*32

def _outline_count(geom):
    ext=geom.get("outline_extension") if isinstance(geom,dict) else None
    if not isinstance(ext,dict) or ext.get("encoding")!="grid_row_col_i8_depth_i16le":
        return None
    raw,n=ext.get("cells_hex"),ext.get("count")
    if (type(n) is not int or not 1<=n<=192 or not isinstance(raw,str)
            or len(raw)!=8*n or not re.fullmatch(r"[0-9a-f]+",raw)):
        return None
    b=bytes.fromhex(raw)
    rc=[(b[i] if b[i]<128 else b[i]-256,b[i+1] if b[i+1]<128 else b[i+1]-256)
        for i in range(0,len(b),4)]
    if len(set(rc))!=n or any(not (-16<=r<28 and -16<=c<48) or (0<=r<12 and 0<=c<32) for r,c in rc):
        return None
    return n


def recover(records,steps,*,full_task=False):
    frames=[];valid=0;reasons={}
    stats={name:dict(valid_frames=0,positive_frames=0,peak=0,peak_tick=None,max_active_taxels=0,first_positive_tick=None,geometry=None,physx_positive_frames=0,physx_peak_n=0,closest_unsigned_m=None,lowest_signed_m=None,max_queried_taxels=0,peak_contact_example=None,contact_point_errors={},contact_points_inside=0,contact_points_total=0,contact_and_tactile_frames=0,contact_points_supported=0,covered_contact_frames=0,covered_contact_and_tactile_frames=0) for name in NAMES}
    source=None;target_mesh_count=None;positive_control=None
    for r in records:
        if full_task:
            if r.get("event") != "sample":
                continue
        elif r.get("event") not in ("restored","step") or not isinstance(r.get("physical_state"),dict):
            continue
        v=(r.get("spatial_truth") or {}).get("flexitac")
        if not isinstance(v,dict): continue
        t=r.get("control_tick")
        if type(t) is not int or not 0<=t<=steps or (frames and t<=frames[-1]["tick"]):
            raise ValueError("invalid taxel tick sequence")
        if v.get("schema")!=SCHEMA or v.get("shape")!=[4,12,32]:
            raise ValueError("invalid taxel layout")
        source=v.get('source',source);target_mesh_count=v.get('target_mesh_count',target_mesh_count)
        positive_control=v.get('positive_control',positive_control)
        pads=[]; extra=[]
        for name in NAMES:
            c=(v.get("channels") or {}).get(name) or {}
            vals=c.get("values")
            observed_outline=None
            if c.get("available") is True and isinstance(vals,list) and len(vals)==SIZE and all(type(x) is int and 0<=x<=255 for x in vals):
                pads.append(bytes(vals).hex())
                st=stats[name];st['valid_frames']+=1
                active=sum(x>0 for x in vals);peak=max(vals)
                if active:
                    st['positive_frames']+=1
                    if st['first_positive_tick'] is None:st['first_positive_tick']=t
                if peak>st['peak']:st['peak']=peak;st['peak_tick']=t
                st['max_active_taxels']=max(st['max_active_taxels'],active)
                geom=c.get("geometry")
                if st["geometry"] is None:st["geometry"]=geom
                if geom==st["geometry"]:
                    n=_outline_count(geom)
                    extended=c.get("outline_values_hex")
                    if (n is not None and isinstance(extended,str) and len(extended)==2*n
                            and re.fullmatch(r"[0-9a-f]+",extended)):
                        observed_outline=extended
                for field,key in (("min_unsigned_distance_m","closest_unsigned_m"),("min_signed_distance_m","lowest_signed_m")):
                    vdist=c.get(field)
                    if isinstance(vdist,(int,float)) and (st[key] is None or vdist<st[key]):st[key]=vdist
                st['max_queried_taxels']=max(st['max_queried_taxels'],c.get('queried_taxels',0))
                ev=c.get('physx_contact') or {}
                load=ev.get('load_n')
                if isinstance(load,(float,int)) and load>1e-6:
                    st['physx_positive_frames']+=1
                    if active:st['contact_and_tactile_frames']+=1
                    covered=False
                    for point in ev.get('points',[]):
                        st['contact_points_total']+=1
                        st['contact_points_inside']+=int(point.get('inside_grid') is True)
                        supported=point.get('supported_taxel') is True
                        st['contact_points_supported']+=int(supported)
                        covered |= supported
                    if covered:
                        st['covered_contact_frames']+=1
                        st['covered_contact_and_tactile_frames']+=int(active>0)
                    if load>st['physx_peak_n']:
                        st['physx_peak_n']=load
                        st['peak_contact_example']=dict(tick=t,signed_m=c.get('min_signed_distance_m'),unsigned_m=c.get('min_unsigned_distance_m'),geometry=c.get('geometry'),**ev)
                err=ev.get('point_error') or ev.get('error')
                if err:st['contact_point_errors'][err]=st['contact_point_errors'].get(err,0)+1
            else:
                pads.append(None)
                reason=str(c.get("reason",v.get("reason","missing or invalid pad")))[:200]
                reasons[reason]=reasons.get(reason,0)+1
            extra.append(observed_outline)
        valid+=any(p is not None for p in pads)
        frame=dict(tick=t,pads=pads)
        if any(p is not None for p in extra):
            frame["outline_pads"]=extra
        frames.append(frame)
    if not frames:return None
    return dict(schema=SCHEMA,shape=[4,12,32],channel_order=list(NAMES),
                encoding="uint8_hex",summary=dict(recorded_samples=len(frames),available_frames=valid,
                unavailable_reasons=reasons,pad_statistics=stats,source=source,target_mesh_count=target_mesh_count,positive_control=positive_control),frames=frames)
