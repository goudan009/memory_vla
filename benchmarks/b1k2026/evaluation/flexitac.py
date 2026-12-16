"""FlexiTac-style four-pad tactile raster from native PhysX contact points.

Not the official Warp-SDF simulator: a discrete contact-manifold projection
onto fitted inward-facing planar pads. No synthetic pixels from link forces.
"""
import os
import numpy as np

SCHEMA = "b1k_flexitac_taxels_v1"
ROWS, COLS = 12, 32
NAMES = tuple(f"{side}_gripper_finger_link{i}" for side in ("left","right") for i in (1,2))
PITCH_M = .002
MAX_FORCE_N = 10.
FACE_TOLERANCE_M = .003


def enabled():
    return os.environ.get("B1K_FLEXOELECTRIC","1") == "1"


def unavailable(reason):
    return dict(schema=SCHEMA,available=False,reason=str(reason)[:200],shape=[4,ROWS,COLS])


def array(x):
    if hasattr(x,"detach"): x=x.detach().cpu().numpy()
    return np.asarray(x)


def rotation(q):
    x,y,z,w=np.asarray(q,dtype=float)
    if not np.isfinite([x,y,z,w]).all() or abs(x*x+y*y+z*z+w*w-1)>1e-3:
        raise ValueError("invalid finger orientation")
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def pad_geometry(vertices, toward_other):
    """Fit fixed nominal layout to actual inward finger bounding face.
    If nominal 64 x 24 mm will not fit, explicitly report effective pitch.
    """
    v=np.asarray(vertices,dtype=float)
    d=np.asarray(toward_other,dtype=float)
    if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all() or not np.isfinite(d).all() or np.linalg.norm(d)<1e-6:
        raise ValueError("invalid pad geometry")
    lo,hi=v.min(0),v.max(0)
    axis=int(np.argmax(np.abs(d)))
    sign=1 if d[axis]>0 else -1
    tangent=sorted([i for i in range(3) if i!=axis],key=lambda i:hi[i]-lo[i])
    row_axis,col_axis=tangent
    extent=np.array([hi[row_axis]-lo[row_axis],hi[col_axis]-lo[col_axis]])
    if np.any(extent<.002): raise ValueError("degenerate pad face")
    span=np.minimum(extent,np.array([ROWS,COLS])*PITCH_M)
    center=(lo+hi)/2
    return dict(normal_axis=axis,normal_sign=sign,face_m=float(hi[axis] if sign>0 else lo[axis]),
                row_axis=row_axis,col_axis=col_axis,
                low_m=[float(center[row_axis]-span[0]/2),float(center[col_axis]-span[1]/2)],
                pitch_m=[float(span[0]/ROWS),float(span[1]/COLS)])


def rasterize(points_local, forces_n, pad):
    """One force contribution to its containing taxel, no spatial invention."""
    points=np.asarray(points_local,dtype=float).reshape(-1,3)
    forces=np.asarray(forces_n,dtype=float).reshape(-1)
    if len(points)!=len(forces) or not np.isfinite(points).all() or not np.isfinite(forces).all():
        raise ValueError("invalid contact manifold")
    grid=np.zeros((ROWS,COLS),dtype=np.float32)
    accepted=0; excluded=0
    for p,f in zip(points,forces):
        if f<=0: continue
        if abs(p[pad["normal_axis"]]-pad["face_m"])>FACE_TOLERANCE_M:
            excluded+=1; continue
        uv=p[[pad["row_axis"],pad["col_axis"]]]
        index=np.floor((uv-pad["low_m"])/pad["pitch_m"]).astype(int)
        if not (0<=index[0]<ROWS and 0<=index[1]<COLS):
            excluded+=1; continue
        grid[tuple(index)]+=f;accepted+=1
    return dict(values=np.rint(np.clip(grid/MAX_FORCE_N,0,1)*255).astype(np.uint8).reshape(-1).tolist(),
                contact_points=accepted,outside_pad_points=excluded,
                pad_force_n=float(grid.sum()))


def sample_robot(robot):
    try:
        import omnigibson as og
        from omnigibson.utils.usd_utils import RigidContactAPI as api
        ids=[i for i,scene in enumerate(og.sim.scenes) if scene is robot.scene]
        if len(ids)!=1: return unavailable("scene unavailable")
        idx=ids[0]; dt=float(og.sim.get_physics_dt())
        if not np.isfinite(dt) or dt<=0: return unavailable("invalid physics dt")
        links={link.prim_path.rsplit("/",1)[-1]:link for link in robot.links.values()}
        if any(n not in links for n in NAMES): return unavailable("four fingers not found")
        paths=set(robot.link_prim_paths)
        view=api._CONTACT_VIEW[idx]
        row_paths=api._ROW_IDX_TO_PATH[idx]; col_paths=api._COL_IDX_TO_PATH[idx]
        row_idx={p:i for i,p in enumerate(row_paths)}
        cols=[i for i,p in enumerate(col_paths) if p not in paths]
        # Native PhysX tensor API: normal force, world point, normal,
        # separation, pair count and start index.
        f,p,n,d,count,start=map(array,view.get_contact_data(dt=dt))
        f=f.reshape(-1);p=p.reshape(-1,3)
        if count.shape!=(len(row_paths),len(col_paths)) or start.shape!=count.shape:
            return unavailable("unexpected contact pair buffer shape")
        if np.any(count<0) or int(count.sum())>=len(f):
            return unavailable("native contact buffer possibly saturated")
        if not cols: return unavailable("external contact columns absent")
        finger_paths={links[k].prim_path for k in NAMES}
        cached=api.get_contact_pairs(idx,query_set=finger_paths,with_set=None,current_only=True)
        active={a for a,b in cached if a in finger_paths and b not in paths}
        poses={}
        vertices={}
        for name in NAMES:
            link=links[name]
            pos,quat=link.get_position_orientation()
            mesh=link.collision_mesh_cpu_data
            if mesh is None: return unavailable("missing finger collision geometry")
            poses[name]=(array(pos),rotation(array(quat)))
            vertices[name]=array(mesh[0])
        channels={}
        for i,name in enumerate(NAMES):
            link=links[name];path=link.prim_path
            if path not in row_idx:
                channels[name]=dict(available=False,reason="missing contact row");continue
            pos,R=poses[name];other=NAMES[i^1];op,OR=poses[other]
            center=pos+R@((vertices[name].min(0)+vertices[name].max(0))/2)
            other_center=op+OR@((vertices[other].min(0)+vertices[other].max(0))/2)
            pad=pad_geometry(vertices[name],R.T@(other_center-center))
            row=row_idx[path]; indices=[]
            for col in cols:
                k=int(count[row,col]); b=int(start[row,col])
                if not k: continue
                if b<0 or b+k>len(f) or b+k>len(p): raise ValueError("invalid contact index")
                indices.extend(range(b,b+k))
            if not indices and path in active:
                channels[name]=dict(available=False,reason="cached contact without manifold");continue
            local=(p[indices]-pos)@R
            channels[name]=dict(available=True,geometry=pad,**rasterize(local,f[indices],pad))
        return dict(schema=SCHEMA,available=any(c["available"] for c in channels.values()),
                    shape=[4,ROWS,COLS],channel_order=list(NAMES),encoding="uint8_fixed_force_scale",
                    max_force_n=MAX_FORCE_N,physics_dt_s=dt,source="PhysX contact manifold projection",
                    channels=channels)
    except Exception as exc:
        return unavailable(type(exc).__name__+": "+str(exc))
