"""N1.7 four-rank recipe invariants; no CUDA or model allocation."""
import copy
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'train'))
from v12_training_config import validate_four_gpu, fingerprint


def request():
    return json.loads((ROOT/'configs/b1k2026_task40_four_gpu.example.json').read_text())


def test_batch_accumulation_is_not_counted_twice():
    value=request()
    validate_four_gpu(value)
    value['finetune']['global_batch_size']=128
    with pytest.raises(ValueError,match='batch equation'):
        validate_four_gpu(value)


def test_formal_gate_matches_scheduler_horizon_and_decoder():
    value=request()
    plan=dict(request=value,data_manifest_sha256='a'*64,source_revision='b'*40,adapter_source_sha256={'worker':'c'*64})
    formal=copy.deepcopy(plan)
    formal['request'].update(engineering_only=False,preflight_only=False,formal_training_number=1)
    formal['request'].pop('stop_after_steps')
    formal['request'].pop('pause_after_steps')
    validate_four_gpu(formal['request'])
    assert fingerprint(formal)==fingerprint(plan)
    formal['request']['finetune']['max_steps']=4
    assert fingerprint(formal)!=fingerprint(plan)
    with pytest.raises(ValueError,match='approved native'):
        validate_four_gpu(formal['request'])


def test_weights_only_checkpoint_is_not_accepted_for_four_rank_resume():
    value=request()
    value['training']['save_only_model']=True
    with pytest.raises(ValueError,match='full-state'):
        validate_four_gpu(value)
