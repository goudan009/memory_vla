"""CPU hook correctness only; no generated values are experiment evidence."""
import random
import numpy as np
import pytest
import torch
from benchmarks.b1k2026.inference.behavior_seed import install
from benchmarks.b1k2026.simulation.behavior_takeover import MODELS


class Wrapper:
    control_mode='temporal_ensemble'
    def reset(self):self.resets=getattr(self,'resets',0)+1
    def act(self,obs):return torch.randn(1,16,23)+float(obs)


def test_two_original_models_share_real_noise_and_keep_global_rng():
    torch.manual_seed(109);np.random.seed(109);random.seed(109)
    before=torch.get_rng_state().clone();python_state=random.getstate();numpy_state=np.random.get_state()
    records=[[],[]];wrappers=[install(Wrapper(),v[1],r.append) for v,r in zip(MODELS.values(),records)]
    for tick in range(3):
        torch.testing.assert_close(wrappers[0].act(1),wrappers[1].act(1),rtol=0,atol=0)
        assert records[0][-1]['noise']==records[1][-1]['noise']
        assert records[0][-1]['request_seed']==42+tick
    assert torch.equal(before,torch.get_rng_state())
    assert random.getstate()==python_state
    np.testing.assert_equal(np.random.get_state(),numpy_state)
    first=records[0][0]['noise'];wrappers[0].reset();wrappers[0].act(1)
    assert records[0][-1]['noise']==first and records[0][-1]['control_tick']==0


def test_exception_restores_rng_and_capture_method():
    w=Wrapper()
    def fail(obs):torch.randn(2);raise RuntimeError('native failure')
    w.act=fail;install(w,next(iter(MODELS.values()))[1],lambda r:None)
    rng=torch.get_rng_state().clone();randn=torch.randn
    with pytest.raises(RuntimeError,match='native failure'):w.act(1)
    assert torch.equal(rng,torch.get_rng_state()) and torch.randn is randn


@pytest.mark.parametrize('seed',[43,True,None])
def test_scope_rejects_seed_change(seed):
    with pytest.raises(ValueError):install(Wrapper(),next(iter(MODELS.values()))[1],lambda r:None,seed)


def test_missing_noise_is_not_pairing_evidence():
    w=Wrapper();w.act=lambda obs:torch.ones(23)
    install(w,next(iter(MODELS.values()))[1],lambda r:None)
    with pytest.raises(ValueError,match='not observed'):w.act(0)
