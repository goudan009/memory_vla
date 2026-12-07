"""Train-only reference selection and distances checked with real evidence."""
from pathlib import Path

import numpy as np
import pytest

from benchmarks.b1k2026.evaluation import behavior_reference as module
from benchmarks.b1k2026.evaluation.behavior_batch import read

ROOT=Path(__file__).resolve().parents[1]
NATIVE=ROOT/'outputs/benchmarks/web/20261206-230417-01fd17f9/native-8000.json'
pytestmark=pytest.mark.skipif(not NATIVE.exists(),reason='host certified native evidence unavailable')


def test_reference_uses_first_actual_certified_train_success():
    refs=module.references([NATIVE])
    assert len(refs)==1
    reference=refs[0]
    assert reference['source_episode_id']==8000
    assert reference['frame']==2033
    assert reference['arm']=='right'
    assert reference['physical_both_fingers_touching'] is True
    report=read(NATIVE)
    actual=next(s for s in report['samples'] if s['frame']==reference['frame'])
    assert actual['physical_state']['truth']['held'] is True
    assert actual['physical_state']['truth']['on_bar'] is False
    assert actual['physical_state']['truth']['grasp_unknown'] is False


@pytest.mark.parametrize('change',[{'split':'test'},{'episode':8187}])
def test_test_sources_cannot_build_reference(monkeypatch,change):
    report=read(NATIVE)
    report['source'].update(change)
    monkeypatch.setattr(module,'read',lambda path:report)
    with pytest.raises(ValueError,match='certified prespecified train'):
        module.references([NATIVE])


def test_failed_native_or_duplicate_cannot_be_counted(monkeypatch):
    with pytest.raises(ValueError,match='unique certified'):
        module.references([NATIVE,NATIVE])
    report=read(NATIVE)
    report['restore_verified']=False
    monkeypatch.setattr(module,'read',lambda path:report)
    with pytest.raises(ValueError,match='certified prespecified train'):
        module.references([NATIVE])


def test_actual_reference_pose_has_zero_self_distance():
    reference=module.references([NATIVE])[0]
    pose=reference['object_from_grasp']
    delta,distance,angle=module.compare_positions(np.asarray([pose['position']]),
        np.asarray([pose['rotation_matrix']]),reference)
    np.testing.assert_allclose(delta,0,atol=1e-12)
    np.testing.assert_allclose(distance,0,atol=1e-12)
    np.testing.assert_allclose(angle,0,atol=1e-12)
