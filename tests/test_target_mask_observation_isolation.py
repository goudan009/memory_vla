"""CPU tests for the pinned native camera adapter; no simulator required."""
import numpy as np
import pytest

from benchmarks.b1k2026.evaluation.target_mask_capture import (
    _InstanceSensorReader, DiagnosticMaskUnavailable, target_mask,
)


class Sensor:
    name = "camera"
    def __init__(self):
        self._modalities = {"rgb", "depth"}
        self._annotators = {"rgb": object(), "depth": object()}
        self.mode = "empty"
        self.obs_calls = []
        self.detached = []
        self.rgb = np.zeros((4, 5, 3), dtype=np.uint8)

    @property
    def modalities(self):
        return self._modalities

    def _add_modality_to_backend(self, mode):
        self._annotators[mode] = object()

    def _remove_modality_from_backend(self, mode):
        self.detached.append(mode)
        self._annotators[mode] = None

    def _get_obs(self):
        self.obs_calls.append(set(self._modalities))
        result = {"rgb": self.rgb}
        if "depth" in self._modalities:
            result["depth"] = np.ones((4, 5))
        if "seg_semantic" in self._modalities:
            if self.mode == "raises":
                raise RuntimeError("max(): input.numel() == 0")
            result["seg_semantic"] = (np.empty((0, 0), dtype=np.int32)
                if self.mode == "empty" else np.ones((4, 5), dtype=np.int32))
        if "seg_instance" in self._modalities:
            result["seg_instance"] = np.ones((4, 5), dtype=np.int32)
        return result, {"seg_instance": {"1": "popcorn_bag_73"}}

    def get_obs(self):
        return self._get_obs()


@pytest.mark.parametrize("mode", ["empty", "raises"])
def test_empty_diagnostic_does_not_modify_policy_observation(mode):
    sensor = Sensor()
    original_modalities = sensor.modalities
    original_get_obs = sensor.get_obs
    reader = _InstanceSensorReader(sensor)
    sensor.mode = mode
    assert sensor.modalities is original_modalities
    assert sensor.get_obs == original_get_obs
    assert set(sensor.get_obs()[0]) == {"rgb", "depth"}
    with pytest.raises(DiagnosticMaskUnavailable):
        reader.read()
    assert sensor.modalities is original_modalities
    assert set(sensor.get_obs()[0]) == {"rgb", "depth"}
    sensor.mode = "valid"
    obs, info = reader.read()
    mask, ids = target_mask(obs["seg_instance"], info["seg_instance"], "popcorn_bag_73")
    assert mask.all() and ids == [1]
    assert sensor.modalities is original_modalities
    assert sensor.obs_calls[-1] == {"rgb", "seg_semantic", "seg_instance"}
    reader.close()
    assert sensor.detached == ["seg_instance", "seg_semantic"]
    assert set(sensor.get_obs()[0]) == {"rgb", "depth"}


def test_native_annotators_are_not_detached():
    sensor = Sensor()
    sensor._modalities.add("seg_semantic")
    existing = object()
    sensor._annotators["seg_semantic"] = existing
    reader = _InstanceSensorReader(sensor)
    reader.close()
    assert sensor._annotators["seg_semantic"] is existing
    assert sensor.detached == ["seg_instance"]


def test_empty_segmentation_cannot_be_mistaken_for_invisible_target():
    with pytest.raises(ValueError):
        target_mask(np.empty((0, 0), dtype=np.int32), {}, "popcorn_bag_73")
