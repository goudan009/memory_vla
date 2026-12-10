"""L2 offline geometry diagnostics. No policy input or privileged training signal."""
import numpy as np


def _vec(x, name):
    a = np.asarray(x, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    return a


def calibrated_ray(pixel_uv, K, world_from_camera, *, verified=False):
    """Pixel must be mapped back into the calibrated, undistorted input image.
    Camera convention: x right, y down, z forward. Pose in metres.
    """
    if not verified:
        raise ValueError("unverified camera calibration or patch-to-pixel mapping")
    uv = np.asarray(pixel_uv, dtype=float)
    k = np.asarray(K, dtype=float)
    t = np.asarray(world_from_camera, dtype=float)
    if uv.shape != (2,) or k.shape != (3, 3) or t.shape != (4, 4):
        raise ValueError("invalid pixel, intrinsics or pose shape")
    if not all(np.isfinite(a).all() for a in (uv, k, t)):
        raise ValueError("nonfinite camera geometry")
    if not np.allclose(t[3], [0, 0, 0, 1]) or not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(t[:3,:3]), 1, atol=1e-5):
        raise ValueError("pose is not a rigid transform")
    if k[0,0] <= 0 or k[1,1] <= 0 or not np.allclose(k[2], [0,0,1]):
        raise ValueError("invalid intrinsics")
    d = t[:3,:3] @ np.linalg.solve(k, [uv[0], uv[1], 1.])
    return t[:3,3].copy(), d / np.linalg.norm(d)


def _rays(origins, directions, weights):
    o, d, w = (np.asarray(a, dtype=float) for a in (origins, directions, weights))
    if o.ndim != 2 or o.shape[1:] != (3,) or d.shape != o.shape or w.shape != (len(o),):
        raise ValueError("expected N x 3 origins/directions and N weights")
    if not all(np.isfinite(a).all() for a in (o,d,w)) or (w < 0).any() or not np.allclose(np.linalg.norm(d, axis=1), 1., atol=1e-5):
        raise ValueError("rays must be finite, unit length; weights nonnegative")
    keep = w > 0
    if not keep.any():
        raise ValueError("no positive attention weight")
    o,d,w = o[keep],d[keep],w[keep]
    return o,d,w/w.sum(),keep


def attention_target_distance(origins, directions, weights, target_point):
    """Expected nearest positive-ray distance to a named *point*, not surface.
    Return distance and forward weight separately; never treat behind-camera
    rays as if they hit the target.
    """
    o,d,w,_ = _rays(origins,directions,weights)
    delta = _vec(target_point,"target point") - o
    depths = np.sum(delta*d, axis=1)
    distance = np.linalg.norm(delta - np.maximum(depths,0)[:,None]*d, axis=1)
    return {"weighted_distance_m": float(w @ distance),
            "forward_weight_fraction": float(w[depths>0].sum()),
            "ray_count": len(w)}


def triangulate_feature(origins, directions, weights, camera_ids, *, same_feature_verified=False, max_condition=1e5):
    """Weighted least squares on *corresponding* rays. Do not pass unrelated
    attention hotspots or distinct points on an extended object.
    """
    if not same_feature_verified:
        return {"valid":False,"reason":"same physical feature not verified"}
    o,d,w,keep = _rays(origins,directions,weights)
    ids=np.asarray(camera_ids,dtype=object)
    if ids.shape != keep.shape:
        raise ValueError("camera id shape mismatch")
    n=len(set(ids[keep].tolist()))
    if n<2:
        return {"valid":False,"reason":"fewer than two distinct views","views":n}
    # Different camera labels at the same optical centre provide no baseline.
    if np.max(np.linalg.norm(o[:,None,:]-o[None,:,:],axis=-1))<1e-6:
        return {"valid":False,"reason":"zero camera baseline","views":n}
    P=np.eye(3)[None,:,:]-d[:,:,None]*d[:,None,:]
    A=np.einsum("n,nij->ij",w,P)
    b=np.einsum("n,nij,nj->i",w,P,o)
    condition=float(np.linalg.cond(A))
    if not np.isfinite(condition) or condition>max_condition:
        return {"valid":False,"reason":"degenerate or nearly parallel rays","views":n}
    x=np.linalg.solve(A,b)
    delta=x-o
    depth=np.einsum("ni,ni->n",delta,d)
    if (depth<=0).any():
        return {"valid":False,"reason":"intersection behind camera","views":n}
    residual=np.linalg.norm(np.einsum("nij,nj->ni",P,delta),axis=1)
    return {"valid":True,"views":n,"point_m":x.tolist(),
            "rms_residual_m":float(np.sqrt(w @ residual**2)),"condition":condition}


def displacement_response(target_delta, endpoint_delta, *, paired_verified=False):
    """Target and predicted endpoint changes in the same frame, metres.
    Not valid for unpaired observations or different execution horizons.
    """
    if not paired_verified:
        return {"valid":False,"reason":"paired intervention not verified"}
    t=_vec(target_delta,"target displacement")
    p=_vec(endpoint_delta,"endpoint displacement")
    denom=float(t@t)
    if denom<=1e-12:
        return {"valid":False,"reason":"zero target displacement"}
    gain=float(p@t/denom)
    return {"valid":True,"gain":gain,"orthogonal_error_m":float(np.linalg.norm(p-gain*t))}
