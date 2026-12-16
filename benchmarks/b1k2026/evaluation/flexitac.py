"""Four FlexiTac-style pads using the official demo signed-SDF penalty law.

R1Pro pad placement and multi-object collision-mesh adaptation are specific to
OmniGibson. The legacy contact rasterizer is retained as a CPU comparison only.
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


# The official ALOHA demo uses a signed mesh SDF, 5000 N/m, 10 N,
# and a taxel plane 1.4 mm outside the collision face (main/Isaac Sim 6.2).
# Adapted to OmniGibson's existing scaled-link-local Warp mesh cache.
STIFFNESS_N_M = 5000.
PLANE_OFFSET_M = .0014
MESH_MAX_DIST_M = .20
try:
    import warp as wp
except ImportError:
    wp = None

if wp is not None:
    @wp.kernel(enable_backward=False)
    def _taxel_mesh_depth(points: wp.array(dtype=wp.vec3),
                          targets: wp.array(dtype=wp.int32),
                          poses: wp.array2d(dtype=wp.float32),
                          meshes: wp.array(dtype=wp.uint64),
                          out: wp.array(dtype=wp.float32)):
        i, j = wp.tid()
        k = targets[j]
        if meshes[k] == wp.uint64(0):
            return
        pos = wp.vec3(poses[k,0],poses[k,1],poses[k,2])
        q = wp.quat(poses[k,3],poses[k,4],poses[k,5],poses[k,6])
        local = wp.quat_rotate_inv(q, points[i]-pos)
        sign = float(0.0)
        face = int(0)
        u = float(0.0)
        v = float(0.0)
        if wp.mesh_query_point(meshes[k],local,0.20,sign,face,u,v):
            near = wp.mesh_eval_position(meshes[k],face,u,v)
            depth = wp.max(-sign*wp.length(local-near),0.0)
            response = wp.min(5000.0*depth/10.0,1.0)
            wp.atomic_max(out,i,response)


def taxel_points(pad):
    """Centers in row-major order, on the outward virtual elastomer plane."""
    r,c=np.meshgrid(np.arange(ROWS),np.arange(COLS),indexing="ij")
    points=np.zeros((ROWS*COLS,3),dtype=np.float32)
    points[:,pad["row_axis"]]=pad["low_m"][0]+(r.ravel()+.5)*pad["pitch_m"][0]
    points[:,pad["col_axis"]]=pad["low_m"][1]+(c.ravel()+.5)*pad["pitch_m"][1]
    points[:,pad["normal_axis"]]=pad["face_m"]+pad["normal_sign"]*PLANE_OFFSET_M
    return points


def normalized_sdf(sdf):
    return np.clip(-np.asarray(sdf)*STIFFNESS_N_M/MAX_FORCE_N,0.,1.)


def sample_robot(robot):
    try:
        import omnigibson as og
        from omnigibson.utils.usd_utils import RigidBodyViewAPI as api
        if wp is None: return unavailable("Warp not installed")
        ids=[i for i,scene in enumerate(og.sim.scenes) if scene is robot.scene]
        if len(ids)!=1: return unavailable("scene unavailable")
        idx=ids[0]; dt=float(og.sim.get_physics_dt())
        links={link.prim_path.rsplit("/",1)[-1]:link for link in robot.links.values()}
        if any(n not in links for n in NAMES): return unavailable("four fingers not found")
        paths=set(robot.link_prim_paths)
        prefix=f"/World/scene_{idx}/"
        # OmniGibson owns scaled collision meshes and live rigid-body poses.
        # Exclude all self links; include all external cached rigid meshes, not
        # only contacts reported by PhysX (SDF also senses the virtual plane).
        targets=[k for path,k in api._PATH_TO_IDX.items() if path.startswith(prefix)
                 and path not in paths and path in api._link_mesh_cache]
        if not targets or api.POSES_GPU is None or api.LINK_MESH_IDS is None:
            return unavailable("external mesh cache unavailable")
        poses={};vertices={};pads={};points=[]
        for name in NAMES:
            link=links[name]
            pos,quat=link.get_position_orientation()
            mesh=link.collision_mesh_cpu_data
            if mesh is None: return unavailable("missing finger collision geometry")
            poses[name]=(array(pos),rotation(array(quat)))
            vertices[name]=array(mesh[0])
        for i,name in enumerate(NAMES):
            pos,R=poses[name];other=NAMES[i^1];op,OR=poses[other]
            center=pos+R@((vertices[name].min(0)+vertices[name].max(0))/2)
            other_center=op+OR@((vertices[other].min(0)+vertices[other].max(0))/2)
            pad=pad_geometry(vertices[name],R.T@(other_center-center))
            pads[name]=pad
            points.append(taxel_points(pad)@R.T+pos)
        device=api.POSES_GPU.device
        world=wp.array(np.concatenate(points).astype(np.float32),dtype=wp.vec3,device=device)
        candidates=wp.array(np.asarray(targets,dtype=np.int32),dtype=wp.int32,device=device)
        values=wp.zeros(4*ROWS*COLS,dtype=wp.float32,device=device)
        wp.launch(_taxel_mesh_depth,dim=(4*ROWS*COLS,len(targets)),
                  inputs=[world,candidates,api.POSES_GPU,api.LINK_MESH_IDS,values],device=device)
        result=values.numpy().reshape(4,-1)
        if not np.isfinite(result).all(): return unavailable("nonfinite SDF response")
        channels={}
        for i,name in enumerate(NAMES):
            row=result[i]
            channels[name]=dict(available=True,geometry=pads[name],
                normalized_values=row.tolist(),
                values=np.rint(row*255).astype(np.uint8).tolist(),
                active_taxels=int(np.count_nonzero(row)))
        return dict(schema=SCHEMA,available=True,shape=[4,ROWS,COLS],
                    channel_order=list(NAMES),encoding="uint8_fixed_force_scale",
                    stiffness_n_m=STIFFNESS_N_M,max_force_n=MAX_FORCE_N,
                    plane_offset_m=PLANE_OFFSET_M,mesh_max_dist_m=MESH_MAX_DIST_M,
                    physics_dt_s=dt,target_mesh_count=len(targets),
                    source="FlexiTac-style signed mesh SDF penalty (OmniGibson collision meshes)",
                    channels=channels)
    except Exception as exc:
        return unavailable(type(exc).__name__+": "+str(exc))
