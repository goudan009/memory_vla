import math

import numpy as np
import pytest

from benchmarks.b1k2026.evaluation.attention_ray_geometry import (
    missing_calibration_reason,
    multiview_point,
    positive_ray_distance,
)


def test_positive_ray_distance_rejects_behind_camera():
    result = positive_ray_distance([0, 0, 0], [1, 0, 0], [2, 1, 0])
    assert result["depth"] == pytest.approx(2)
    assert result["residual"] == pytest.approx(1)
    with pytest.raises(ValueError, match="front"):
        positive_ray_distance([0, 0, 0], [1, 0, 0], [-1, 0, 0])


def test_multiview_point_uses_positive_weighted_intersection():
    point = np.array([2.0, 1.0, 3.0])
    origins = np.array([[-2.0, 1.0, 3.0], [2.0, -3.0, 3.0], [2.0, 1.0, -1.0]])
    directions = point - origins
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    result = multiview_point(origins, directions, [1, 2, 0.5])
    assert result["valid"] is True
    assert result["effective_views"] == 3
    assert np.asarray(result["point"]) == pytest.approx(point)
    assert result["weighted_ray_residual"] == pytest.approx(0, abs=1e-10)


def test_multiview_point_fails_closed_for_parallel_or_single_view():
    parallel = multiview_point(
        [[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 0, 0]], [1, 1]
    )
    assert parallel["valid"] is False
    single = multiview_point(
        [[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 1, 0]], [1, 0]
    )
    assert single["valid"] is False
    assert single["effective_views"] == 1


def test_calibration_requirements_are_explicit():
    assert "intrinsics" in missing_calibration_reason({})
    complete = {
        "intrinsics": {},
        "world_from_camera": {},
        "processing_pixel_to_ray": {},
    }
    assert missing_calibration_reason(complete) is None
