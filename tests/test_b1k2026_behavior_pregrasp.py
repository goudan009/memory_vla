"""Fixed train boundary binds complete real original actions; no policy rollout."""
import json
from pathlib import Path

import pytest

from benchmarks.b1k2026.simulation import behavior_acceptance as module

ROOT=Path(__file__).resolve().parents[1]
NATIVE=ROOT/'outputs/benchmarks/web/20261206-230417-01fd17f9/native-8000.json'


def test_other_train_and_heldout_have_no_boundary():
    for episode in (8001,8002,8187,8182,8188):
        assert module.pregrasp_selection({'episode':episode},None) is None


@pytest.mark.skipif(not NATIVE.exists(),reason='actual host train certification unavailable')
def test_real_original_actions_bind_preselected_open_close_boundary():
    import h5py
    import torch
    native=json.loads(NATIVE.read_text())
    with h5py.File(native['source']['raw']['path'],'r') as h5:
        actions=torch.as_tensor(h5['data'][native['source']['raw']['group']]['action'][:])
    result=module.pregrasp_selection(native['source'],actions)
    assert result['frame']==2012
    assert tuple(actions.shape)==(3879,23)
    assert actions[2011,-1].item()==1 and actions[2012,-1].item()==-1
    with pytest.raises(ValueError,match='same-source'):
        module.pregrasp_selection(native['source'],actions[:10])
    changed=dict(native['source'],split='test')
    with pytest.raises(ValueError,match='same-source'):
        module.pregrasp_selection(changed,actions)
