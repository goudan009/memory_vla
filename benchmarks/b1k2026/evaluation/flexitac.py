"""Four FlexiTac-style pads using the official demo signed-SDF penalty law.

R1Pro pad placement and multi-object collision-mesh adaptation are specific to
OmniGibson. The legacy contact rasterizer is retained as a CPU comparison only.
"""
# Promoted from the accepted FlexiTac research worker (source Git blob dd967d1383191602dfaf55453cdbfa8d501b6942).
# Recorder-only: this module must not be used as a policy input by default.
import os
import numpy as np

SCHEMA = "b1k_flexitac_taxels_v1"
ROWS, COLS = 12, 32
NAMES = tuple(f"{side}_gripper_finger_link{i}" for side in ("left","right") for i in (1,2))
PITCH_M = .002
# Optional sparse continuation of the same physical 2-mm lattice.
OUTLINE_MARGIN_CELLS = 16
MAX_OUTLINE_TAXELS = 192
MAX_TOTAL_OUTLINE_TAXELS = 256
OUTLINE_ENCODING = "grid_row_col_i8_depth_i16le"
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


def fit_contact_surface(vertices, faces, toward_other):
    """Fit the broad inward-facing collision surface, not a global extreme.

    The patch is fixed in finger coordinates; each taxel is projected onto
    the real collision surface along its fitted inward normal. No force is
    used to move the sensor or manufacture a response.
    """
    v=np.asarray(vertices,dtype=float)
    f=np.asarray(faces,dtype=int).reshape(-1,3)
    if not len(f) or f.min()<0 or f.max()>=len(v):
        raise ValueError("invalid finger triangles")
    base=pad_geometry(v,toward_other)
    axis,sign=base["normal_axis"],base["normal_sign"]
    ra,ca=base["row_axis"],base["col_axis"]
    tri=v[f]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(cross,axis=1)
    # Use all triangles with substantial projected area. Winding may differ
    # between imported collision meshes, so select by absolute normal.
    good=(area>1e-12)&(np.abs(cross[:,axis])>=.65*area)
    if not good.any():raise ValueError("no inward-facing finger surface")
    tr=tri[good]
    weights=np.abs(cross[good,axis])
    centers=tr.mean(axis=1)
    # Group by normal coordinate (1 mm bins). Choose the largest plane
    # in the inward half of the geometry, not the most extreme vertex.
    pos=centers[:,axis]*sign
    middle=(v[:,axis].min()+v[:,axis].max())*.5*sign
    inward=pos>=middle
    if not inward.any():inward=np.ones(len(pos),dtype=bool)
    bins=np.rint(pos/.001).astype(int)
    candidates=np.unique(bins[inward])
    chosen=max(candidates,key=lambda b:float(weights[(bins==b)&inward].sum()))
    selected=(np.abs(pos-chosen*.001)<=.0015)&inward
    patch=tr[selected].reshape(-1,3)
    lo,hi=patch.min(0),patch.max(0)
    span=np.minimum(np.array([hi[ra]-lo[ra],hi[ca]-lo[ca]]),np.array([ROWS,COLS])*PITCH_M)
    if np.any(span<.002):raise ValueError("degenerate inward face")
    center=(lo+hi)/2
    base.update(face_m=float(np.average(centers[selected,axis],weights=weights[selected])),
                low_m=[float(center[ra]-span[0]/2),float(center[ca]-span[1]/2)],
                pitch_m=[float(span[0]/ROWS),float(span[1]/COLS)],
                placement="inward_collision_surface",surface_area_m2=float(weights[selected].sum()*.5))
    # Locate each cell on the selected surface using projected barycentric
    # coordinates. Only use intersections close to the selected plane.
    points=taxel_points(base).astype(float)
    xy=points[:,[ra,ca]]
    a=tr[:,0][:,[ra,ca]]; b=tr[:,1][:,[ra,ca]]-a; c=tr[:,2][:,[ra,ca]]-a
    den=b[:,0]*c[:,1]-b[:,1]*c[:,0]
    supported=np.zeros(len(points),dtype=bool)
    for i,p in enumerate(xy):
        q=p-a
        u=np.divide(q[:,0]*c[:,1]-q[:,1]*c[:,0],den,out=np.full(len(den),np.inf),where=np.abs(den)>1e-12)
        w=np.divide(b[:,0]*q[:,1]-b[:,1]*q[:,0],den,out=np.full(len(den),np.inf),where=np.abs(den)>1e-12)
        mask=(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)
        if not mask.any():continue
        depths=tr[mask,0,axis]+u[mask]*(tr[mask,1,axis]-tr[mask,0,axis])+w[mask]*(tr[mask,2,axis]-tr[mask,0,axis])
        depths=depths[np.abs(depths-base["face_m"])<=.003]
        if len(depths):
            points[i,axis]=sign*np.max(sign*depths)+sign*PLANE_OFFSET_M
            supported[i]=True
    base["surface_taxels"]=int(supported.sum())
    if not supported.any():raise ValueError("no taxels project onto inward surface")
    return base,points.astype(np.float32),supported


# Fixed R1Pro distal contact-side mounting references, measured in Eng035
# finger-local coordinates (right finger 1/2; left uses mirrored hardware
# with the same named local mesh geometry). Calibration is fixed before
# execution; these are not live contacts or pressure inputs.
MOUNT_REFERENCES = {1: (-.0045,-.0140,-.0375), 2: (.0045,.0140,-.0375)}

def fit_fixed_distal_surface(vertices, faces, finger_number):
    """Select the real distal surface containing the calibrated reference.
    Use projected triangle intersections, not a global bounding-box extreme.
    """
    v=np.asarray(vertices,dtype=float)
    f=np.asarray(faces,dtype=int).reshape(-1,3)
    ref=np.asarray(MOUNT_REFERENCES[finger_number])
    axis,ra,ca=1,0,2
    tri=v[f]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(cross,axis=1)
    good=(area>1e-12)&(np.abs(cross[:,axis])>=.55*area)
    tr=tri[good]; normals=cross[good]; weights=np.abs(normals[:,axis])
    if not len(tr):raise ValueError("no distal surface triangles")
    a=tr[:,0][:,[ra,ca]]; b=tr[:,1][:,[ra,ca]]-a; c=tr[:,2][:,[ra,ca]]-a
    den=b[:,0]*c[:,1]-b[:,1]*c[:,0]
    def intersections(uv):
        q=uv-a
        u=np.divide(q[:,0]*c[:,1]-q[:,1]*c[:,0],den,out=np.full(len(den),np.inf),where=np.abs(den)>1e-12)
        w=np.divide(b[:,0]*q[:,1]-b[:,1]*q[:,0],den,out=np.full(len(den),np.inf),where=np.abs(den)>1e-12)
        mask=(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)
        ids=np.flatnonzero(mask)
        return ids,tr[ids,0,axis]+u[ids]*(tr[ids,1,axis]-tr[ids,0,axis])+w[ids]*(tr[ids,2,axis]-tr[ids,0,axis])
    # Locate a real triangle directly under the fixed reference.
    ids,depths=intersections(ref[[ra,ca]])
    if not len(ids):raise ValueError("mount reference does not project to finger collision mesh")
    best=int(np.argmin(np.abs(depths-ref[axis])))
    anchor_id=int(ids[best]);plane=float(depths[best])
    if abs(plane-ref[axis])>.006:raise ValueError("mount reference too far from actual finger surface")
    sign=1 if normals[anchor_id,axis]>0 else -1
    # Keep the connected distal surface around the reference. Expand through
    # triangles sharing edges/vertices (quantized for imported duplicate vertices).
    center=tr.mean(1)
    near=(np.abs(center[:,axis]-plane)<=.004)&(normals[:,axis]*sign>0)
    near &= (center[:,ca]<=ref[ca]+.032)&(center[:,ca]>=ref[ca]-.032)
    near &= (np.abs(center[:,ra]-ref[ra])<=.016)
    near[anchor_id]=True
    vertex_keys=[{tuple(np.rint(p/1e-5).astype(int)) for p in t} for t in tr]
    selected={anchor_id}; used=set(vertex_keys[anchor_id]); remaining=set(np.flatnonzero(near))-selected
    while remaining:
        add={j for j in remaining if vertex_keys[j]&used}
        if not add:break
        for j in add:used.update(vertex_keys[j])
        selected.update(add);remaining-=add
    selected=np.array(sorted(selected),dtype=int)
    patch=tr[selected].reshape(-1,3)
    lo,hi=patch.min(0),patch.max(0)
    span=np.minimum(hi[[ra,ca]]-lo[[ra,ca]],np.array([ROWS,COLS])*PITCH_M)
    if np.any(span<.002):raise ValueError("distal contact surface too small")
    low=np.clip(ref[[ra,ca]]-span/2,lo[[ra,ca]],hi[[ra,ca]]-span)
    pad=dict(normal_axis=axis,normal_sign=sign,face_m=plane,row_axis=ra,col_axis=ca,
             low_m=low.tolist(),pitch_m=(span/np.array([ROWS,COLS])).tolist(),
             placement="fixed_distal_contact_calibrated",reference_local_m=ref.tolist(),
             surface_area_m2=float(weights[selected].sum()*.5))
    pts=taxel_points(pad).astype(float);mask=np.zeros(len(pts),dtype=bool)
    for i,p in enumerate(pts):
        js,ds=intersections(p[[ra,ca]])
        ok=np.isin(js,selected)&(np.abs(ds-plane)<=.006)
        if ok.any():
            pts[i,axis]=sign*np.max(sign*ds[ok])+sign*PLANE_OFFSET_M;mask[i]=True
    if not mask.any():raise ValueError("no supported distal taxels")
    pad["surface_taxels"]=int(mask.sum())
    return pad,pts.astype(np.float32),mask


def fit_v2_distal_surface(vertices, faces, finger_number, *, include_outline=False):
    """Fixed 2 mm FlexiTac-V2 lattice fitted to the distal collision surface.

    Search a finite set of fixed mount origins; require the calibrated
    distal reference and a 6 mm neighborhood to lie inside the array.
    Do not shrink the pitch or fill cells without mesh support.
    """
    v=np.asarray(vertices,dtype=float)
    f=np.asarray(faces,dtype=int).reshape(-1,3)
    ref=np.asarray(MOUNT_REFERENCES[finger_number])
    previous,_,_=fit_fixed_distal_surface(v,f,finger_number)
    axis,ra,ca=1,0,2
    sign=previous["normal_sign"]; plane=previous["face_m"]
    tri=v[f]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(cross,axis=1)
    lo,hi=tri.min(1),tri.max(1)
    # Include adjacent collision pieces when they intersect the distal
    # envelope, not just triangles whose centroids happen to lie inside.
    good=(area>1e-12)&(sign*cross[:,axis]>=.45*area)
    good &= (lo[:,axis]<=plane+.006)&(hi[:,axis]>=plane-.006)
    good &= (lo[:,ra]<=ref[ra]+.018)&(hi[:,ra]>=ref[ra]-.018)
    good &= (lo[:,ca]<=ref[ca]+.032)&(hi[:,ca]>=ref[ca]-.012)
    tr=tri[good]
    if not len(tr):raise ValueError("no distal V2 surface")
    a=tr[:,0][:,[ra,ca]];b=tr[:,1][:,[ra,ca]]-a;c=tr[:,2][:,[ra,ca]]-a
    den=b[:,0]*c[:,1]-b[:,1]*c[:,0]
    span=np.array([ROWS,COLS])*PITCH_M
    ref_uv=ref[[ra,ca]]
    # Anchor the distal 12 mm region inside the grid. Candidate origins
    # come from geometry and fixed reference, independent of live forces.
    pmin=tr[:,:, [ra,ca]].reshape(-1,2).min(0)
    pmax=tr[:,:, [ra,ca]].reshape(-1,2).max(0)
    def origins(k):
        lower=ref_uv[k]+.006-span[k]; upper=ref_uv[k]-.006
        seeds=[pmin[k],pmin[k]-.001,pmax[k]-span[k],(pmin[k]+pmax[k]-span[k])/2,
               ref_uv[k]-span[k]/2,previous["low_m"][k]]
        return np.unique(np.round(np.clip(seeds+[x+d for x in seeds for d in (-.002,.002)],lower,upper),6))
    rr,cc=np.meshgrid(np.arange(ROWS),np.arange(COLS),indexing="ij")
    uv0=np.stack([rr.ravel()+.5,cc.ravel()+.5],axis=-1)*PITCH_M
    def project(low, offsets=uv0):
        uv=offsets+low
        q=uv[:,None,:]-a[None,:,:]
        u=np.divide(q[:,:,0]*c[:,1]-q[:,:,1]*c[:,0],den,out=np.full(q.shape[:2],np.inf),where=np.abs(den)>1e-12)
        w=np.divide(b[:,0]*q[:,:,1]-b[:,1]*q[:,:,0],den,out=np.full(q.shape[:2],np.inf),where=np.abs(den)>1e-12)
        with np.errstate(invalid="ignore"):
            depth=tr[:,0,axis]+u*(tr[:,1,axis]-tr[:,0,axis])+w*(tr[:,2,axis]-tr[:,0,axis])
            valid=(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)&(np.abs(depth-plane)<=.006)
        # Outermost surface on the contact side of the finger.
        signed=np.where(valid,sign*depth,-np.inf).max(1)
        mask=np.isfinite(signed)
        pts=np.zeros((len(uv),3),dtype=np.float32)
        pts[:,[ra,ca]]=uv
        pts[:,axis]=np.where(mask,sign*signed,plane)+sign*PLANE_OFFSET_M
        return pts,mask,uv
    best=None
    for x in origins(0):
        for z in origins(1):
            low=np.array([x,z]);pts,mask,uv=project(low)
            # Preserve local support near the reference first, then maximize
            # total supported area. Penalize a shifted grid only on ties.
            local=np.linalg.norm(uv-ref_uv,axis=1)<=.008
            near_count=int((local&mask).sum())
            score=(near_count,int(mask.sum()),-float(np.linalg.norm(low+span/2-ref_uv)))
            if best is None or score>best[0]:best=(score,low,pts,mask)
    _,low,pts,mask=best
    if not mask.any():raise ValueError("no supported V2 taxels")
    # Static, compact mask and signed depth map in micrometers; unsupported
    # cells have no physical position/response and are marked by the mask.
    depth_um=np.rint((pts[:,axis]-plane)*1e6).astype("<i2")
    pad=dict(previous,low_m=low.tolist(),pitch_m=[PITCH_M,PITCH_M],
             placement="fixed_distal_v2_2mm",surface_taxels=int(mask.sum()),
             support_mask_hex=np.packbits(mask,bitorder="little").tobytes().hex(),
             normal_depth_um_hex=depth_um.tobytes().hex(),
             nominal_grid_mm=[ROWS*2,COLS*2],
             legacy_surface_taxels=previous["surface_taxels"])
    if include_outline:
        try:
            extra_pts,description,status=outline_extension(low,pmin,pmax,axis,plane,project)
        except (ValueError,TypeError,OverflowError,FloatingPointError):
            # The optional future coverage cannot invalidate an old pad.
            extra_pts=np.empty((0,3),dtype=np.float32)
            description,status=None,"bounded_geometry_unavailable"
        pad["outline_status"]=status
        if description is not None:
            pad["outline_extension"]=description
        return pad,pts,mask,extra_pts
    return pad,pts,mask


def outline_extension(low,pmin,pmax,axis,plane,project):
    """Project only real off-grid taxels with the same recorded 2-mm phase."""
    empty=np.empty((0,3),dtype=np.float32)
    # Bounds of all eligible collision triangles. Cells beyond the nominal
    # pad are not synthesized and a too-large layout is never clipped.
    first=np.ceil((pmin-low)/PITCH_M-.5-1e-7).astype(int)
    last=np.floor((pmax-low)/PITCH_M-.5+1e-7).astype(int)
    if (np.any(first < -OUTLINE_MARGIN_CELLS)
            or np.any(last >= np.asarray((ROWS,COLS))+OUTLINE_MARGIN_CELLS)):
        return empty,None,"bounded_geometry_unavailable"
    ids=np.array([(r,c) for r in range(first[0],last[0]+1) for c in range(first[1],last[1]+1)
                  if not (0<=r<ROWS and 0<=c<COLS)],dtype=int).reshape(-1,2)
    if not len(ids):
        return empty,None,"no_additional_support"
    cells=[]; coords=[]
    for start in range(0,len(ids),64):
        block=ids[start:start+64]
        xyz,valid,_=project(low,(block+.5)*PITCH_M)
        cells.extend(block[valid])
        coords.extend(xyz[valid])
    if not cells:
        return empty,None,"no_additional_support"
    if len(cells)>MAX_OUTLINE_TAXELS:
        return empty,None,"bounded_geometry_unavailable"
    rc=np.asarray(cells,dtype=np.int8)
    extra_pts=np.asarray(coords,dtype=np.float32)
    packed=np.empty(len(rc),dtype=[("row","i1"),("col","i1"),("depth_um","<i2")])
    packed["row"],packed["col"]=rc.T
    packed["depth_um"]=np.rint((extra_pts[:,axis]-plane)*1e6).astype("<i2")
    return extra_pts,dict(encoding=OUTLINE_ENCODING,count=len(rc),cells_hex=packed.tobytes().hex()),"collision_backed_lattice"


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
                          out: wp.array(dtype=wp.float32),
                          nearest: wp.array(dtype=wp.float32),
                          signed_min: wp.array(dtype=wp.float32),
                          hit_counts: wp.array(dtype=wp.int32)):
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
            distance = wp.length(local-near)
            wp.atomic_min(nearest,i,distance)
            wp.atomic_min(signed_min,i,sign*distance)
            wp.atomic_add(hit_counts,i,1)
            depth = wp.max(-sign*distance,0.0)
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


def contact_evidence(robot,idx,links,poses,pads,masks,dt):
    """Independent PhysX evidence, never used to synthesize SDF taxels."""
    try:
        from omnigibson.utils.usd_utils import RigidContactAPI as api
        view=api._CONTACT_VIEW[idx]
        rows=api._ROW_IDX_TO_PATH[idx];cols=api._COL_IDX_TO_PATH[idx]
        self_paths=set(robot.link_prim_paths)
        external=[j for j,p in enumerate(cols) if p not in self_paths]
        matrix=array(view.get_contact_force_matrix(dt=dt))
        out={}
        for name in NAMES:
            path=links[name].prim_path
            if path not in rows:continue
            i=rows.index(path)
            norms=np.linalg.norm(matrix[i,external],axis=-1)
            out[name]={"load_n":float(norms.sum()),"pairs":[cols[j] for j,v in zip(external,norms) if v>1e-6][:12]}
        try:
            f,p,n,d,count,start=map(array,view.get_contact_data(dt=dt))
            f=f.reshape(-1);p=p.reshape(-1,3)
            if count.shape!=(len(rows),len(cols)) or start.shape!=count.shape:
                raise ValueError("unexpected contact buffer shape")
            if int(count.sum())>=len(f):raise ValueError("contact buffer saturated")
            for name in NAMES:
                path=links[name].prim_path
                if path not in rows:continue
                i=rows.index(path);pos,R=poses[name];pad=pads[name];points=[]
                for j in external:
                    k,b=int(count[i,j]),int(start[i,j])
                    if k<=0:continue
                    if b<0 or b+k>len(f) or b+k>len(p):raise ValueError("invalid contact buffer index")
                    for force,world in zip(f[b:b+k],p[b:b+k]):
                        if force<=0:continue
                        local=(world-pos)@R
                        uv=local[[pad["row_axis"],pad["col_axis"]]]
                        cell=(uv-pad["low_m"])/pad["pitch_m"]
                        gap=float((local[pad["normal_axis"]]-pad["face_m"])*pad["normal_sign"]-PLANE_OFFSET_M)
                        inside=bool(0<=cell[0]<ROWS and 0<=cell[1]<COLS)
                        supported=bool(inside and masks[name][int(cell[0])*COLS+int(cell[1])])
                        points.append({"object":cols[j],"force_n":float(force),"local_m":local.tolist(),
                                       "plane_gap_m":gap,"cell":cell.tolist(),
                                       "inside_grid":inside,"supported_taxel":supported})
                out[name]["points"]=sorted(points,key=lambda x:-x["force_n"])[:8]
        except Exception as exc:
            for v in out.values():v["point_error"]=str(exc)[:160]
        return out
    except Exception as exc:
        return {name:{"error":str(exc)[:160]} for name in NAMES}


_CONTROL={}
def positive_control(device):
    key=str(device)
    if key in _CONTROL:return _CONTROL[key]
    verts=np.array([[-.01,-.01,-.01],[.01,-.01,-.01],[.01,.01,-.01],[-.01,.01,-.01],
                    [-.01,-.01,.01],[.01,-.01,.01],[.01,.01,.01],[-.01,.01,.01]],dtype=np.float32)
    tris=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[3,7,6],[3,6,2],[0,4,7],[0,7,3],[1,2,6],[1,6,5]],dtype=np.int32)
    mesh=wp.Mesh(points=wp.array(verts,dtype=wp.vec3,device=device),indices=wp.array(tris.ravel(),dtype=wp.int32,device=device))
    pts=wp.array(np.array([[.009,0,0],[.006,0,0],[.011,0,0]],dtype=np.float32),dtype=wp.vec3,device=device)
    ids=wp.array([0],dtype=wp.int32,device=device)
    poses=wp.array(np.array([[0,0,0,0,0,0,1]],dtype=np.float32),dtype=wp.float32,device=device)
    meshes=wp.array([mesh.id],dtype=wp.uint64,device=device)
    out=wp.zeros(3,dtype=wp.float32,device=device)
    nearest=wp.full(3,value=.2,dtype=wp.float32,device=device)
    signed=wp.full(3,value=.2,dtype=wp.float32,device=device)
    hits=wp.zeros(3,dtype=wp.int32,device=device)
    wp.launch(_taxel_mesh_depth,dim=(3,1),inputs=[pts,ids,poses,meshes,out,nearest,signed,hits],device=device)
    response=out.numpy()
    if not np.allclose(response,[.5,1.,0.],atol=1e-3):
        raise ValueError("SDF positive control failed: "+str(response.tolist()))
    _CONTROL[key]=dict(expected=[.5,1.,0.],observed=response.tolist(),signed_m=signed.numpy().tolist())
    return _CONTROL[key]


_PAD_CACHE={}
def sample_robot(robot, *, include_outline=False):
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
        poses={};vertices={};faces={};pads={};points=[];masks=[];extra_points=[]
        for name in NAMES:
            link=links[name]
            pos,quat=link.get_position_orientation()
            mesh=link.collision_mesh_cpu_data
            if mesh is None: return unavailable("missing finger collision geometry")
            poses[name]=(array(pos),rotation(array(quat)))
            vertices[name]=array(mesh[0]);faces[name]=array(mesh[1])
        for i,name in enumerate(NAMES):
            pos,R=poses[name]
            key=(id(links[name]),i%2+1,include_outline)
            if key not in _PAD_CACHE:
                _PAD_CACHE[key]=fit_v2_distal_surface(vertices[name],faces[name],i%2+1,include_outline=include_outline)
            pad,local,mask,*extra=_PAD_CACHE[key]
            pads[name]=pad;masks.append(mask)
            points.append(local@R.T+pos)
            if extra:
                extra_points.append(extra[0]@R.T+pos)
        core=4*ROWS*COLS
        if sum(map(len,extra_points))>MAX_TOTAL_OUTLINE_TAXELS:
            # Keep all baseline signals even if an unexpected model exceeds the
            # fixed budget. Do not select a biased subset of the new outline.
            extra_points=[]
            pads={n:{k:v for k,v in p.items() if k!="outline_extension"} for n,p in pads.items()}
            for p in pads.values():p["outline_status"]="bounded_geometry_unavailable"
        xyz=np.concatenate(points+extra_points).astype(np.float32)
        size=len(xyz)
        device=api.POSES_GPU.device
        control=positive_control(device)
        world=wp.array(xyz,dtype=wp.vec3,device=device)
        candidates=wp.array(np.asarray(targets,dtype=np.int32),dtype=wp.int32,device=device)
        values=wp.zeros(size,dtype=wp.float32,device=device)
        nearest=wp.full(size,value=MESH_MAX_DIST_M,dtype=wp.float32,device=device)
        signed_min=wp.full(size,value=MESH_MAX_DIST_M,dtype=wp.float32,device=device)
        hits=wp.zeros(size,dtype=wp.int32,device=device)
        wp.launch(_taxel_mesh_depth,dim=(size,len(targets)),
                  inputs=[world,candidates,api.POSES_GPU,api.LINK_MESH_IDS,values,nearest,signed_min,hits],device=device)
        all_values=values.numpy()
        result=all_values[:core].reshape(4,-1)
        distances=nearest.numpy()[:core].reshape(4,-1)
        signed=signed_min.numpy()[:core].reshape(4,-1)
        hit_counts=hits.numpy()[:core].reshape(4,-1)
        evidence=contact_evidence(robot,idx,links,poses,pads,dict(zip(NAMES,masks)),dt)
        if not np.isfinite(result).all(): return unavailable("nonfinite SDF response")
        channels={}; at=core
        for i,name in enumerate(NAMES):
            row=result[i].copy();row[~masks[i]]=0
            channels[name]=dict(available=True,geometry=pads[name],
                normalized_values=row.tolist(),
                values=np.rint(row*255).astype(np.uint8).tolist(),
                active_taxels=int(np.count_nonzero(row)),
                min_unsigned_distance_m=float(distances[i][masks[i] & (hit_counts[i]>0)].min()) if (masks[i] & (hit_counts[i]>0)).any() else None,
                min_signed_distance_m=float(signed[i][masks[i] & (hit_counts[i]>0)].min()) if (masks[i] & (hit_counts[i]>0)).any() else None,
                queried_taxels=int(np.count_nonzero(masks[i] & (hit_counts[i]>0))),
                physx_contact=evidence.get(name))
            n=len(extra_points[i]) if extra_points else 0
            if n:
                tail=all_values[at:at+n]
                if np.isfinite(tail).all():
                    channels[name]["outline_values_hex"]=np.rint(tail*255).astype(np.uint8).tobytes().hex()
                at+=n
        return dict(schema=SCHEMA,available=True,shape=[4,ROWS,COLS],
                    channel_order=list(NAMES),encoding="uint8_fixed_force_scale",
                    stiffness_n_m=STIFFNESS_N_M,max_force_n=MAX_FORCE_N,nominal_pitch_m=PITCH_M,
                    plane_offset_m=PLANE_OFFSET_M,mesh_max_dist_m=MESH_MAX_DIST_M,
                    physics_dt_s=dt,target_mesh_count=len(targets),positive_control=control,
                    source="FlexiTac-style signed mesh SDF penalty (OmniGibson collision meshes)",
                    channels=channels)
    except Exception as exc:
        return unavailable(type(exc).__name__+": "+str(exc))
