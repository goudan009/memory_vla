import json

import pytest

from benchmarks.b1k2026.evaluation.behavior_physical import summarize


def test_no_samples_cannot_be_reference(tmp_path):
    path=tmp_path/'readback.json'
    path.write_text(json.dumps(dict(samples=[],source={'split':'train'},source_sha256={},assets={},
        semantics='1000Hz readback',passed=False)))
    r=summarize(path)
    assert r['samples']==0
    assert r['control_hz'] is None
    assert r['preliminary_reference_candidates']==[]
    assert r['reference_thresholds'] is None


def test_duplicate_real_frame_is_rejected(tmp_path):
    path=tmp_path/'readback.json'
    path.write_text(json.dumps(dict(samples=[dict(frame=2),dict(frame=2)])))
    with pytest.raises(ValueError,match='unique monotonic'):
        summarize(path)


def test_actual_readback_archive_preserves_missing_geometry(tmp_path):
    from pathlib import Path
    import numpy as np
    from benchmarks.b1k2026.evaluation.behavior_physical import export
    root=Path(__file__).resolve().parents[1]
    source=root/'outputs/benchmarks/web/20261206-222506-5be303c0/train-8000.json'
    if not source.exists():pytest.skip('host readback unavailable')
    result=export(source,tmp_path/'physical')
    assert result['samples']==406
    assert result['arms']['right']['both_fingers_touching']==129
    assert result['preliminary_reference_candidates']==[]
    assert result['control_hz'] is None
    with np.load(tmp_path/'physical/physical.npz',allow_pickle=False) as a:
        assert np.isnan(a['right_object_from_grasp_xyz_m']).all()
        assert a['right_dual_finger_contact'].sum()==129
        assert 'joint_jerk' not in a


def test_native_frequency_does_not_imply_successful_reference(tmp_path):
    # Schema-only test: a verified frequency must not turn failed certification
    # into successful-train reference evidence.
    path=tmp_path/'native.json'
    path.write_text(json.dumps(dict(samples=[],source={'split':'train'},source_sha256={},assets={},
        semantics='one initial exact-source restore',runtime_dt={'control':1/30},
        restore_verified=False,passed=False)))
    r=summarize(path)
    assert r['control_hz']==30
    assert r['restore_verified'] is False
    assert r['preliminary_reference_candidates']==[]
    assert r['reference_thresholds'] is None


def test_reference_candidates_require_this_arm_not_other_arm(tmp_path):
    # Synthetic unit fixture only, never written to experiment evidence.
    pose=dict(position=[0,0,0],quaternion=[0,0,0,1])
    grasp=dict(pose,frame_id='fixture-only')
    state=dict(frame=1,joint_positions=[0],joint_velocities=[0],
        object_poses={'bag':pose},truth=dict(held=True,grasp_unknown=False,on_bar=False),
        grasp_by_arm={'left':'-1','right':'1'},grasp_frames={'left':grasp,'right':grasp},
        physical_contacts={})
    path=tmp_path/'native.json'
    path.write_text(json.dumps(dict(samples=[dict(frame=1,physical_state=state)],
        source={'split':'train'},source_sha256={},assets={},
        semantics='one initial exact-source restore',runtime_dt={'control':1/30},
        restore_verified=True,passed=True)))
    r=summarize(path)
    assert [v['arm'] for v in r['preliminary_reference_candidates']]==['right']


def test_actual_verified_geometry_and_runtime_limits():
    from pathlib import Path
    import numpy as np
    source=Path(__file__).resolve().parents[1]/'outputs/benchmarks/web/20261206-224354-0a4557f1/train-8000.json'
    if not source.exists():pytest.skip('host geometry readback unavailable')
    r=summarize(source)
    assert r['passed_readback'] and r['samples']==406
    for arm in ('left','right'):
        assert r['arms'][arm]['geometry_valid']==406
        assert r['arms'][arm]['contact_known']==406
        assert len(r['arms'][arm]['frame_ids'])==1
        assert r['arms'][arm]['frame_ids'][0].startswith('r1pro-inner-collision-support-center:')
        for pose in r['arms'][arm]['object_from_grasp']:
            rot=np.asarray(pose['rotation_matrix'])
            np.testing.assert_allclose(rot.T@rot,np.eye(3),atol=1e-6)
    assert sum(j['has_limit'] for j in r['joint_mapping'])==22
    assert r['joint_mapping_consistent']
    assert r['preliminary_reference_candidates']==[]
