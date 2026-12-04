"""Observation-only camera ray packing for the R1Pro kinematic adapter.

This is a geometry primitive, not a registered processor or a calibration
source. All input transforms must be measured from the actual preprocessing
of the image and the verified robot camera mounting. Pixel coordinates use
the conventional integer-centred pinhole convention. No depth or simulator
object state is accepted. Single current RGB frame per view only.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraView:
    original_hw: tuple
    augmented_hw: tuple
    intrinsic: np.ndarray
    base_from_optical: np.ndarray
    original_from_augmented: np.ndarray
    # Optional intermediate real-image domains in augmented coordinates.
    # Needed when rotation or padding after cropping creates invalid pixels
    # whose inverse map still lies inside the original image rectangle.
    valid_domains: tuple = ()


def _matrix(value, shape, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"invalid {name}")
    return value


def _hw(value):
    if len(value) != 2 or any(int(x) != x or x <= 0 for x in value):
        raise ValueError("invalid image dimensions")
    return tuple(map(int, value))


def view_rays(view, grid, spatial_merge_size):
    """Return merged visual-cell centres as rays in robot-base coordinates.

    The caller must verify the installed Qwen image processor's merged
    row-major ordering and resize-only mapping to image_grid_thw. The
    augmented dimensions are before Qwen's resize. Unknown crops/padding
    in that second stage must be rejected by the caller.
    """
    if int(spatial_merge_size) != spatial_merge_size or spatial_merge_size < 1:
        raise ValueError("invalid spatial merge size")
    m = int(spatial_merge_size)
    if len(grid) != 3 or any(int(x) != x or x <= 0 for x in grid):
        raise ValueError("invalid image_grid_thw")
    t, h, w = map(int, grid)
    if t != 1 or h % m or w % m:
        raise ValueError("only single-frame divisible image grids supported")
    rows, cols = h // m, w // m
    h0, w0 = _hw(view.original_hw)
    ha, wa = _hw(view.augmented_hw)
    k = _matrix(view.intrinsic, (3, 3), "intrinsic")
    a = _matrix(view.original_from_augmented, (3, 3), "pixel transform")
    p = _matrix(view.base_from_optical, (4, 4), "camera pose")
    r = p[:3, :3]
    if (not np.allclose(p[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(r), 1, atol=1e-5)):
        raise ValueError("camera pose must be a proper rigid transform")
    if (not np.allclose(k[2], [0, 0, 1], atol=1e-6)
            or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(a[2], [0, 0, 1], atol=1e-6)):
        raise ValueError("expected pinhole intrinsics and affine pixel transform")
    yy, xx = np.meshgrid((np.arange(rows) + .5) * ha / rows - .5,
                         (np.arange(cols) + .5) * wa / cols - .5,
                         indexing="ij")
    aug = np.stack([xx.ravel(), yy.ravel(), np.ones(rows * cols)], axis=-1)
    original = aug @ a.T
    uv = original[:, :2]
    valid = ((uv[:, 0] >= -.5) & (uv[:, 0] < w0 - .5)
             & (uv[:, 1] >= -.5) & (uv[:, 1] < h0 - .5))
    for hw, inverse in view.valid_domains:
        dh, dw = _hw(hw)
        domain = _matrix(inverse, (3, 3), "intermediate pixel transform")
        if not np.allclose(domain[2], [0, 0, 1], atol=1e-6):
            raise ValueError("intermediate pixel transform must be affine")
        uv_domain = aug @ domain.T
        valid &= ((uv_domain[:, 0] >= -.5) & (uv_domain[:, 0] < dw - .5)
                  & (uv_domain[:, 1] >= -.5) & (uv_domain[:, 1] < dh - .5))
    local = np.linalg.solve(k, original.T).T
    direction = local @ r.T
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    origin = np.broadcast_to(p[:3, 3], direction.shape).copy()
    origin[~valid] = 0
    direction[~valid] = 0
    return origin.astype(np.float32), direction.astype(np.float32), valid


def pack_image_rays(views_by_sample, image_grid_thw, image_mask,
                    attention_mask, spatial_merge_size):
    """Pack actual image cells into full VLM sequence, including left padding.

    views_by_sample is in EXACT processor image order (native T*V), not
    camera-name order guessed from metadata. image_mask is the native
    input_ids == config.image_token_id mask. Mismatched grids/token counts
    fail rather than silently truncate. Other positions remain invalid.
    """
    grids = np.asarray(image_grid_thw)
    im = np.asarray(image_mask)
    attn = np.asarray(attention_mask)
    if (im.ndim != 2 or attn.shape != im.shape or im.dtype != np.bool_
            or attn.dtype != np.bool_ or (im & ~attn).any()):
        raise ValueError("invalid native image or attention mask")
    b, s = im.shape
    if len(views_by_sample) != b or grids.ndim != 2 or grids.shape[1] != 3:
        raise ValueError("invalid image batch")
    if sum(len(views) for views in views_by_sample) != len(grids):
        raise ValueError("grid and view count mismatch")
    origin = np.zeros((b, s, 3), np.float32)
    direction = np.zeros_like(origin)
    valid = np.zeros((b, s), bool)
    offset = 0
    for i, views in enumerate(views_by_sample):
        positions = np.flatnonzero(im[i])
        consumed = 0
        for view in views:
            o, d, v = view_rays(view, grids[offset], spatial_merge_size)
            offset += 1
            indices = positions[consumed:consumed + len(v)]
            if len(indices) != len(v):
                raise ValueError("image grid exceeds native image token count")
            # A single image is expanded to a contiguous run by Qwen.
            if len(indices) > 1 and np.any(np.diff(indices) != 1):
                raise ValueError("non-contiguous tokens within one image")
            origin[i, indices], direction[i, indices], valid[i, indices] = o, d, v
            consumed += len(v)
        if consumed != len(positions):
            raise ValueError("unused native image tokens")
    return dict(ray_origin=origin, ray_direction=direction, ray_valid=valid)
