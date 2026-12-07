"""Regression against real native measurements; fixtures are never results."""
from pathlib import Path

import numpy as np
import pytest

from benchmarks.b1k2026.evaluation.behavior_batch import read
from benchmarks.b1k2026.evaluation.behavior_geometry import MeasuredGeometry

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT/'outputs/benchmarks/web/20261206-224354-0a4557f1/train-8000.json'
HISTORY = ROOT/'Output/B1k2026/engineering/behavior-diagnostics/historical-v001'
pytestmark = pytest.mark.skipif(not CALIBRATION.exists() or not HISTORY.exists(),
    reason='host native measurements and historical traces unavailable')


@pytest.fixture(scope='module')
def geometry():
    return MeasuredGeometry(CALIBRATION)


def test_both_centers_and_orientations_match_all_real_native_frames(geometry):
    result = geometry.validate()
    assert set(result) == {'left','right'}
    for row in result.values():
        assert row['samples'] == 406
        assert row['position_error_max_m'] < 1e-5
        assert row['angle_error_max_rad'] < 1e-5
    # Neither definition is a controller EEF origin or a certified factory TCP.
    assert all(g['frame_id'].startswith('r1pro-inner-collision-support-center:')
        for g in geometry.geometry.values())


def test_historical_mapping_against_independent_actual_eef_samples(geometry):
    import json
    for model in ('008-12k','021-20k','V0.1-20k'):
        for episode in (8187,8182,8188):
            report = read(HISTORY/f'{model}-{episode}.json')
            rows = [json.loads(line) for line in (ROOT/report['trace_path']).open()]
            steps = [r for r in rows if r['event']=='step']
            for row in (steps[0],steps[len(steps)//2],steps[-1]):
                for arm in ('left','right'):
                    eef = (geometry.transform(row['physical_state'],arm+'_gripper_link') @ geometry.eef_offsets[arm])[:3,3]
                    observed = row['grasp_kinematics']['arms'][arm]['eef_world_m']
                    assert np.linalg.norm(eef-observed) < 1e-5


def test_missing_joint_vector_cannot_be_reconstructed(geometry):
    state = dict(geometry.report['samples'][0]['physical_state'],joint_positions=[0.0]*27)
    with pytest.raises(ValueError,match='actual joint positions'):
        geometry.transform(state,'right_gripper_link')
