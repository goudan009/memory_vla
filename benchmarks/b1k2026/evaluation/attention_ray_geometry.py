"""Fail-closed geometry from attention-weighted camera rays.

This module is diagnostic-only. It does not infer missing calibration, turn
token heatmaps into detections, or merge different target surfaces into one
physical point. Callers must provide the exact camera origins/directions and a
single physical target-point definition in the same world frame.
"""
from __future__ import annotations

import math

import numpy as np


def _unit_directions(value):
    directions = np.asarray(value, dtype=np.float64)
    if directions.ndim != 2 or directions.shape[1] != 3 or not len(directions):
        raise ValueError("camera directions must be a non-empty Nx3 array")
    if not np.isfinite(directions).all():
        raise ValueError("camera directions must be finite")
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("camera direction has zero length")
    if np.any(np.abs(lengths - 1.0) > 1e-6):
        raise ValueError("camera directions must be unit vectors")
    return directions


def positive_ray_distance(origin, direction, point, *, min_depth=1e-9):
    """Return the positive depth of ``point`` along one unit camera ray."""
    origin = np.asarray(origin, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)
    direction = _unit_directions(np.asarray(direction, dtype=np.float64)[None])[0]
    if origin.shape != (3,) or point.shape != (3,):
        raise ValueError("origin and point must be length-3 vectors")
    if not (np.isfinite(origin).all() and np.isfinite(point).all()):
        raise ValueError("ray geometry must be finite")
    depth = float(np.dot(point - origin, direction))
    if depth <= min_depth:
        raise ValueError("target is not in front of the camera")
    residual = point - (origin + depth * direction)
    return dict(
        depth=depth,
        residual=float(np.linalg.norm(residual)),
        projection=origin + depth * direction,
    )


def multiview_point(origins, directions, weights, *, max_condition=1e8):
    """Weighted least-squares intersection of positive camera rays.

    Minimizes ``sum(w * ||(I - d d^T)(x - o)||^2)``. A result is emitted only
    when all rays place the solution in front of the camera, directions are not
    parallel, at least two views contribute, and the 3x3 normal matrix is
    well-conditioned.
    """
    origins = np.asarray(origins, dtype=np.float64)
    directions = _unit_directions(directions)
    weights = np.asarray(weights, dtype=np.float64)
    if origins.shape != directions.shape or origins.shape[1] != 3:
        raise ValueError("origins and directions must both be Nx3")
    if weights.shape != (len(origins),):
        raise ValueError("weights must have one value per camera ray")
    if not (np.isfinite(origins).all() and np.isfinite(weights).all()):
        raise ValueError("ray geometry must be finite")
    if len(origins) < 2 or np.count_nonzero(weights > 0) < 2:
        return dict(
            valid=False,
            reason="需要至少两个有效相机视角",
            effective_views=int(np.count_nonzero(weights > 0)),
        )
    if np.any(weights < 0) or float(weights.sum()) <= 0:
        raise ValueError("ray weights must be non-negative with positive mass")
    active = weights > 0
    unit = directions[active]
    if np.min(np.linalg.norm(unit[:, None, :] - unit[None, :, :], axis=2)
              + np.eye(len(unit))) <= 1e-6:
        return dict(
            valid=False,
            reason="相机射线近似平行",
            effective_views=int(active.sum()),
        )

    normals = np.eye(3)[None, :, :] - unit[:, :, None] * unit[:, None, :]
    normal = np.einsum("n,nij->ij", weights[active], normals)
    rhs = np.einsum("n,nij,nj->i", weights[active], normals, origins[active])
    condition = float(np.linalg.cond(normal))
    if not math.isfinite(condition) or condition > max_condition:
        return dict(
            valid=False,
            reason="多视角几何条件数过大",
            effective_views=int(active.sum()),
            condition=condition,
        )
    point = np.linalg.solve(normal, rhs)
    depths = np.einsum("ni,ni->n", point[None, :] - origins, directions)
    if np.any(depths <= 1e-9):
        return dict(
            valid=False,
            reason="解不在全部有效相机前方",
            effective_views=int(active.sum()),
            condition=condition,
            depths=depths.tolist(),
        )
    residuals = np.linalg.norm(
        np.einsum("nij,nj->ni", normals, point[None, :] - origins[active]),
        axis=1,
    )
    total_weight = float(weights[active].sum())
    weighted_residual = float(np.sqrt(
        np.dot(weights[active], residuals ** 2) / total_weight
    ))
    return dict(
        valid=True,
        point=point.tolist(),
        effective_views=int(active.sum()),
        condition=condition,
        depths=depths.tolist(),
        ray_residuals=residuals.tolist(),
        weighted_ray_residual=weighted_residual,
    )


def missing_calibration_reason(camera):
    """Report why an archived camera record cannot enter geometry yet."""
    required = ("intrinsics", "world_from_camera", "processing_pixel_to_ray")
    missing = [key for key in required if not isinstance(camera.get(key), dict)]
    if missing:
        return "缺少已认证几何：" + "、".join(missing)
    return None
