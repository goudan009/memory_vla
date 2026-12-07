import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.b1k2026.evaluation.behavior_archive import export, plot_kinematics


def test_actual_nine_trace_numeric_roundtrip(tmp_path):
    history=Path(__file__).resolve().parents[1]/'Output/B1k2026/engineering/behavior-diagnostics/historical-v001'
    if not history.exists():
        pytest.skip('host history not available')
    out=tmp_path/'archive'
    result=export(history,out)
    assert len(result['entries'])==9
    assert all(e['control_hz']==30 for e in result['entries'])
    for entry in result['entries']:
        with np.load(out/entry['archive'],allow_pickle=False) as data:
            n=entry['measured_samples']
            assert data['joint_acceleration'].shape[0]==n-1
            assert data['joint_jerk'].shape[0]==n-2
            assert data['applied_post_te_action'].shape==(n-1,23)
            assert 'physical_contacts' not in data
    with pytest.raises(FileExistsError):
        export(history,out)
    plot_kinematics(out)
    assert len(list(out.glob('*.svg')))==9
    with pytest.raises(FileExistsError):
        plot_kinematics(out)
