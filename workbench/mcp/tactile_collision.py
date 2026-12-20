"""Read-only R1Pro tactile coverage audit; only the pinned native robot asset."""

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from threading import Lock

ASSET = Path("/nvme3/datasets/b1k2026-assets/data/omnigibson-robot-assets/models/r1pro/usd/r1pro.usda")
ASSET_SHA = "6029617cdd3aefce981428058a1c82cffe6af20ae61dc5be1da7334342c3bc52"
ASSET_BYTES = 131100140
NATIVE = Path("/nvme3/envs/b1k2026-sim/bin/python")
ISAAC = Path("/opt/isaac-sim-5.1")
NAMES = tuple(f"{side}_gripper_finger_link{i}" for side in ("left","right") for i in (1,2))
SCHEMA = "workbench-r1pro-tactile-collision-audit-v1"
_LOCK = Lock()
_CACHE = {}


def _verified_usda():
    if ASSET.resolve(strict=True) != ASSET:
        raise ValueError("R1Pro asset path differs from registration")
    with ASSET.open("rb") as body:
        first = os.fstat(body.fileno())
        if not stat.S_ISREG(first.st_mode) or first.st_size != ASSET_BYTES:
            raise ValueError("R1Pro asset size differs from registration")
        raw = body.read(ASSET_BYTES+1)
        last = os.fstat(body.fileno())
    if ((first.st_ino,first.st_size,first.st_mtime_ns)!=(last.st_ino,last.st_size,last.st_mtime_ns)
            or len(raw)!=ASSET_BYTES or hashlib.sha256(raw).hexdigest()!=ASSET_SHA):
        raise ValueError("R1Pro asset digest mismatch")
    return raw


def _fan(counts, indices):
    at=0
    faces=[]
    for n in counts:
        if n<3 or at+n>len(indices):
            raise ValueError("invalid collision polygon")
        faces.extend((indices[at],indices[at+i+1],indices[at+i+2]) for i in range(n-2))
        at+=n
    if at!=len(indices) or not faces:
        raise ValueError("invalid collision face sequence")
    return faces


def _collision_triangles(stage, names):
    import numpy as np
    from pxr import Gf, UsdGeom
    if abs(UsdGeom.GetStageMetersPerUnit(stage)-1.)>1e-8:
        raise ValueError("unexpected R1Pro USD units")
    links={name:[] for name in names}
    for prim in stage.Traverse():
        name=prim.GetName()
        if name in links:
            links[name].append(prim)
    cache=UsdGeom.XformCache()
    for name in names:
        if len(links[name])!=1:
            raise ValueError("R1Pro finger link is not unique")
        root=links[name][0]
        # Match OmniGibson: apply baked world scale, but remove the scaled
        # link's rigid rotation and translation before projecting.
        pose = cache.GetLocalToWorldTransform(root).RemoveScaleShear()
        if abs(pose.GetDeterminant()-1.) > 1e-4:
            raise ValueError("unexpected reflected R1Pro link pose")
        inverse=pose.GetInverse()
        chunks=[]
        found=set()
        def visit(prim, collision=False):
            authored=prim.GetMetadata("apiSchemas")
            kinds=set(prim.GetAppliedSchemas())
            if authored is not None:
                kinds.update(authored.GetAppliedItems())
            collision=collision or bool(kinds & {"PhysicsCollisionAPI","PhysxCollisionAPI"})
            if collision and prim.IsA(UsdGeom.Gprim):
                if not prim.IsA(UsdGeom.Mesh):
                    raise ValueError("R1Pro collision uses a non-mesh shape")
                k=prim.GetName()
                if k in found:
                    raise ValueError("duplicate R1Pro collision mesh")
                found.add(k)
                mesh=UsdGeom.Mesh(prim)
                points=mesh.GetPointsAttr().Get()
                counts=mesh.GetFaceVertexCountsAttr().Get()
                indices=mesh.GetFaceVertexIndicesAttr().Get()
                if points is None or counts is None or indices is None or not 0 < len(points) <= 30000:
                    raise ValueError("missing or oversized R1Pro finger collision mesh")
                if len(indices)>120000 or min(indices,default=-1)<0 or max(indices,default=-1)>=len(points):
                    raise ValueError("R1Pro collision indices out of bounds")
                local=cache.GetLocalToWorldTransform(prim)
                w=[tuple(inverse.Transform(local.Transform(Gf.Vec3d(*pt)))) for pt in points]
                chunks.append(np.asarray(w,dtype=np.float32)[_fan(counts,indices)])
            for child in prim.GetChildren():
                visit(child,collision)
        visit(root)
        if not chunks:
            raise ValueError("no R1Pro collision mesh")
        triangles=np.concatenate(chunks).astype(float)
        if len(triangles)>40000 or not np.isfinite(triangles).all():
            raise ValueError("invalid or oversized R1Pro collision triangles")
        yield name, triangles, len(found)


def _audit_pad(tri, g):
    import numpy as np
    # Coordinate and byte dimensions were verified by the registered geometry
    # reader. This replays exactly its u/w triangle gates at those locations.
    pitch=np.asarray(g["pitch_m"],float)
    if not np.allclose(pitch,[.002,.002],atol=1e-9,rtol=0):
        raise ValueError("not a recorded 2 mm FlexiTac pad")
    y,x,z=g["normal_axis"],g["row_axis"],g["col_axis"]
    sign,plane=g["normal_sign"],g["face_m"]
    ref=np.asarray(g["reference_local_m"],float)
    origin=np.asarray(g["low_m"],float)
    norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(norm,axis=1)
    lo,hi=tri.min(1),tri.max(1)
    front=(area>1e-12)&(sign*norm[:,y]>0)
    angle=(area>1e-12)&(sign*norm[:,y]>=.45*area)
    distal=(lo[:,y]<=plane+.006)&(hi[:,y]>=plane-.006)
    distal&=(lo[:,x]<=ref[x]+.018)&(hi[:,x]>=ref[x]-.018)
    distal&=(lo[:,z]<=ref[z]+.032)&(hi[:,z]>=ref[z]-.012)
    a=tri[:,0][:,[x,z]]; b=tri[:,1][:,[x,z]]-a; c=tri[:,2][:,[x,z]]-a
    den=b[:,0]*c[:,1]-b[:,1]*c[:,0]
    def project(cells):
        stages=[]
        depths=[]
        for part in np.array_split(cells, max(1,(len(cells)+11)//12)):
            uv=origin+(part+.5)*pitch
            q=uv[:,None,:]-a[None,:,:]
            u=np.divide(q[:,:,0]*c[:,1]-q[:,:,1]*c[:,0],den,
                        out=np.full(q.shape[:2],np.inf),where=np.abs(den)>1e-12)
            w=np.divide(b[:,0]*q[:,:,1]-b[:,1]*q[:,:,0],den,
                        out=np.full(q.shape[:2],np.inf),where=np.abs(den)>1e-12)
            with np.errstate(invalid="ignore"):
                depth=tri[:,0,y]+u*(tri[:,1,y]-tri[:,0,y])+w*(tri[:,2,y]-tri[:,0,y])
                hit=(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)
                valid=hit&angle&distal&(np.abs(depth-plane)<=.006)
                best=np.where(valid, sign*depth, -np.inf).max(1)
            stages.append(np.stack([hit.any(1),(hit&front).any(1),(hit&angle).any(1),
                (hit&angle&distal).any(1),np.isfinite(best)],axis=1))
            depths.extend(sign*best)
        return np.concatenate(stages,axis=0),np.asarray(depths)

    grid=np.array([(i,j) for i in range(12) for j in range(32)])
    tests,depths=project(grid)
    native=np.unpackbits(np.frombuffer(bytes.fromhex(g["support_mask_hex"]),dtype=np.uint8),bitorder="little").astype(bool)
    observed=tests[:,-1]
    common=native & observed
    # The recorder stores float32 positions plus its signed 1.4 mm offset.
    native_depth=np.frombuffer(bytes.fromhex(g["normal_depth_um_hex"]),dtype="<i2")
    err=(depths[common]+sign*.0014-plane)*1e6-native_depth[common]
    max_err=None if not len(err) else round(float(np.abs(err).max()),3)
    missing=~native
    reasons={}
    prior=np.ones(len(grid),dtype=bool)
    for label,t in zip(("no_projected_surface","no_inward_intersection","inward_normal_below_threshold",
                        "outside_distal_triangle_limits","outside_depth_limit"),tests.T):
        reasons[label]=int((missing&prior&~t).sum())
        prior=t
    reasons["static_geometry_but_unrecorded"]=int((missing&observed).sum())
    margin={}
    for side,cells in (
            ("row_low",[(i,j) for i in range(-4,0) for j in range(32)]),
            ("row_high",[(i,j) for i in range(12,16) for j in range(32)]),
            ("col_low",[(i,j) for i in range(12) for j in range(-4,0)]),
            ("col_high",[(i,j) for i in range(12) for j in range(32,36)])):
        screen,_=project(np.array(cells))
        margin[side]=int(screen[:,-1].sum())
    same=bool(np.array_equal(native,observed))
    forecast=None
    if same and max_err is not None and max_err<=20.:
        # Validate the future collector on the same real grid and exact mesh,
        # without evaluating or writing simulated contact/pressure.
        from benchmarks.b1k2026.evaluation.flexitac import outline_extension
        region=tri[angle&distal][:,:,[x,z]].reshape(-1,2)
        def future_project(low,offsets):
            if not np.array_equal(low,origin):
                raise ValueError("outline proposal may not shift the baseline origin")
            bits,height=project(offsets/pitch-.5)
            valid=bits[:,-1]
            uv=low+offsets
            positions=np.zeros((len(uv),3),dtype=np.float32)
            positions[:,[x,z]]=uv
            positions[:,y]=np.where(valid,height,plane)+sign*.0014
            return positions,valid,uv
        _,descriptor,status=outline_extension(origin,region.min(0),region.max(0),y,plane,future_project)
        forecast=dict(count=descriptor["count"] if descriptor else 0,status=status)
    return dict(recorded=int(native.sum()), replay=int(observed.sum()),
        changed_cells=int((native!=observed).sum()), max_supported_depth_error_um=max_err,
        usable_for_diagnosis=same and max_err is not None and max_err<=20.,
        unrecorded_cells_by_first_gate=reasons, supported_beyond_current_grid_to_8mm=margin,
        future_outline_projection=forecast)


def _cpu_worker(pads):
    from pxr import Sdf, Usd
    raw=_verified_usda()
    layer=Sdf.Layer.CreateAnonymous("r1pro.usda")
    if not layer.ImportFromString(raw.decode("utf-8")) or layer.subLayerPaths:
        raise ValueError("cannot parse the pinned R1Pro layer")
    del raw
    stage=Usd.Stage.Open(layer,load=Usd.Stage.LoadNone)
    if stage is None:
        raise ValueError("cannot open the pinned R1Pro stage")
    result={}
    for name,tri,parts in _collision_triangles(stage,NAMES):
        result[name]=dict(collision_meshes=parts,triangles=len(tri),**_audit_pad(tri,pads[name]))
    from benchmarks.b1k2026.evaluation.flexitac import MAX_TOTAL_OUTLINE_TAXELS
    forecast=[p["future_outline_projection"] for p in result.values()]
    count=sum(p["count"] for p in forecast if p is not None)
    return dict(schema=SCHEMA,available=True,asset_sha256=ASSET_SHA,
        native_mask_and_depth_reproduced=all(p["usable_for_diagnosis"] for p in result.values()),
        future_outline_total=count if all(p is not None and p["status"] in ("collision_backed_lattice","no_additional_support") for p in forecast) and count<=MAX_TOTAL_OUTLINE_TAXELS else None,
        pads=result)


def _usd_extension(root):
    """Select the existing Kit 5.1 OpenUSD binding, without starting Kit."""
    root=root.resolve(strict=True)
    packages=[]
    for folder in ("extscache","kit/extscore","kit/exts","exts"):
        for entry in sorted((root/folder).glob("omni.usd.libs*")):
            if not entry.is_dir():
                continue
            ext=entry.resolve(strict=True)
            if not ext.is_relative_to(root):
                continue
            if ".cp3" in ext.name and ".cp311" not in ext.name:
                continue
            for p in (ext,ext/"python",ext/"lib/python",ext/"bindings-python"):
                if not (p/"pxr/Tf/__init__.py").is_file() or not (p/"pxr/Sdf/__init__.py").is_file():
                    continue
                paths=tuple(x for x in (ext/"bin",ext/"lib") if x.is_dir())
                if paths and (p,paths) not in packages:
                    packages.append((p,paths))
    # Do not mix two OpenUSD ABI builds or turn this into a search over
    # workstation directories. Multiple visible versions are ambiguous.
    if len(packages)!=1:
        raise ValueError("registered Isaac OpenUSD Python binding not unique")
    return packages[0]


def _run_audit(root, payload):
    # Use the checked installed simulator numerical interpreter, not Kit,
    # a simulator job, GPU, exchange files, network or caller shell input.
    setup=ISAAC/"setup_python_env.sh"
    if not all(p.is_file() for p in (NATIVE,setup,ISAAC/"VERSION")):
        return dict(available=False,reason="注册的 CPU USD 解析环境不可用")

    try:
        usd_python,usd_libs=_usd_extension(ISAAC)
    except (OSError,ValueError) as exc:
        return dict(available=False,reason=str(exc)[:160])
    env={k:os.environ[k] for k in ("PATH","LANG","LC_ALL") if k in os.environ}
    env.update(ISAAC_PATH=str(ISAAC),PYTHONPATH=os.pathsep.join((str(usd_python),root)),
        LD_LIBRARY_PATH=os.pathsep.join(map(str,usd_libs)),PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="",NVIDIA_VISIBLE_DEVICES="void",
        OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PXR_WORK_THREAD_LIMIT="1")
    try:
        proc=subprocess.run(["/bin/bash","--noprofile","--norc","-c",
            'source "$1" >&2 && export PYTHONPATH="$3:$PYTHONPATH" LD_LIBRARY_PATH="$4:$LD_LIBRARY_PATH" && exec "$2" -m workbench.mcp.tactile_collision --cpu-worker',
            "r1pro-tactile-static",str(setup),str(NATIVE),str(usd_python),os.pathsep.join(map(str,usd_libs))],cwd=root,env=env,text=True,
            input=payload,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=50,check=False)
    except (OSError,subprocess.TimeoutExpired):
        return dict(available=False,reason="注册的 CPU USD 解析失败或超时")
    if proc.returncode or len(proc.stdout)>32768:
        return dict(available=False,reason="注册的 CPU USD 解析失败")
    try:
        value=json.loads(proc.stdout)
    except ValueError:
        return dict(available=False,reason="CPU USD 解析没有返回诊断")
    if not isinstance(value,dict) or value.get("schema")!=SCHEMA:
        return dict(available=False,reason="CPU USD 诊断身份不一致")
    return value


def audit_registered_geometry(root, result):
    pads=result["pads"]
    if set(pads)!=set(NAMES):
        raise ValueError("exact four-pad geometry required")
    payload=json.dumps(pads,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":"))
    if len(payload)>8192:
        raise ValueError("tactile geometry exceeds its fixed bound")
    if not _LOCK.acquire(blocking=False):
        return dict(available=False,reason="单个只读碰撞审计正在运行")
    try:
        if payload not in _CACHE:
            outcome=_run_audit(str(root),payload)
            if not outcome.get('available'):
                return outcome
            if len(_CACHE)>=4:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[payload]=outcome
        return _CACHE[payload]
    finally:
        _LOCK.release()


if __name__=="__main__" and sys.argv[1:]==["--cpu-worker"]:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU,(35,35))
    resource.setrlimit(resource.RLIMIT_AS,(3*1024**3,3*1024**3))
    try:
        result=_cpu_worker(json.loads(sys.stdin.read(8193)))
    except (ImportError,OSError,ValueError,RuntimeError,TypeError,AttributeError,KeyError) as exc:
        result=dict(schema=SCHEMA,available=False,reason=(type(exc).__name__+": "+str(exc))[:240])
    print(json.dumps(result,ensure_ascii=True,allow_nan=False,separators=(",",":")))
