import numpy as np
import pytest

from benchmarks.b1k2026.kinematic_camera_geometry import (
    CameraView, pack_image_rays, view_rays,
)


def view(**kwargs):
    spec = dict(
        original_hw=(4, 8), augmented_hw=(4, 8),
        intrinsic=np.array([[4., 0., 3.5], [0., 4., 1.5], [0., 0., 1.]]),
        base_from_optical=np.eye(4),
        original_from_augmented=np.eye(3),
    )
    spec.update(kwargs)
    return CameraView(**spec)


def test_rectangular_grid_and_optical_axis():
    origin, direction, valid = view_rays(view(), [1, 2, 6], 2)
    assert direction.shape == (3, 3)
    np.testing.assert_allclose(direction[1], [0, 0, 1], atol=1e-6)
    assert direction[0, 0] < 0 < direction[2, 0]
    assert valid.all()
    np.testing.assert_allclose(origin, 0)


def test_padding_masks_and_translation():
    # Pad two rows at top and bottom; valid cells only in the original image.
    a = np.eye(3)
    a[1, 2] = -2
    p = np.eye(4)
    p[:3, 3] = [1, 2, 3]
    v = view(augmented_hw=(8, 8), original_from_augmented=a,
             base_from_optical=p)
    origin, direction, valid = view_rays(v, [1, 8, 4], 2)
    assert valid.tolist() == [False, False, True, True, True, True, False, False]
    np.testing.assert_allclose(origin[valid], np.tile([1, 2, 3], (4, 1)))
    np.testing.assert_allclose(direction[~valid], 0)


def test_left_padding_and_separated_views():
    image = np.array([[False, False, True, True, True, False, True, False],
                      [False, True, False, False, False, False, False, False]])
    attention = np.array([[False, True, True, True, True, True, True, True],
                          [True] * 8])
    out = pack_image_rays([[view(), view()], [view()]],
                          [[1, 2, 6], [1, 2, 2], [1, 2, 2]],
                          image, attention, 2)
    assert out["ray_origin"].shape == (2, 8, 3)
    np.testing.assert_array_equal(out["ray_valid"], image)
    np.testing.assert_allclose(out["ray_direction"][~image], 0)


def test_reject_token_mismatch():
    with pytest.raises(ValueError, match="exceeds"):
        pack_image_rays([[view()]], [[1, 2, 6]],
                        np.ones((1, 2), bool), np.ones((1, 2), bool), 2)


def test_reject_invalid_camera_rotation():
    p = np.eye(4)
    p[0, 0] = -1
    with pytest.raises(ValueError, match="rigid"):
        view_rays(view(base_from_optical=p), [1, 2, 2], 2)
