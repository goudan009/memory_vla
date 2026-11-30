import copy
import json
from pathlib import Path

import pytest

from benchmarks.b1k2026.training.config import validate_two_gpu, fingerprint
from benchmarks.b1k2026.training.metrics import sampling_progress


def test_sampling_epoch_uses_actual_anchors_and_never_fills_missing_metrics():
    datasets = [dict(raw_frames=583195,stride1_anchors=580495,effective_anchors=72645)]
    result = sampling_progress([dict(samples=384000)],dict(datasets=datasets,effective_anchors=72645))
    assert result['sampling_equivalent_epoch'] == pytest.approx(5.2859797646)
    assert result['raw_frames'] == 583195
    assert result['stride1_anchors'] == 580495
    assert result['consumed_decisions'] == 384000
    assert sampling_progress([],None)['sampling_equivalent_epoch'] is None
    assert sampling_progress([dict(samples=0)],dict(effective_anchors=72645))['sampling_equivalent_epoch'] == 0


@pytest.mark.parametrize('stride',[1,2,4,8])
@pytest.mark.parametrize('micro,accum',[(8,4),(16,2),(32,1)])
def test_stride_and_hardware_preserve_batch64(stride,micro,accum):
    value=json.loads((Path(__file__).resolve().parents[1]/'configs/b1k2026_task40_two_gpu.example.json').read_text())
    value.update(observation_stride=stride,sampling_phase=0,microbatch=micro,engineering_only=True,
                 preflight_only=True,pause_after_steps=50,stop_after_steps=100)
    value['finetune'].update(global_batch_size=2*micro,gradient_accumulation_steps=accum)
    validate_two_gpu(value)
    value['gradient_checkpointing']=False
    validate_two_gpu(value)
    for invalid in (True,0,3,'8'):
        with pytest.raises(ValueError,match='observation_stride'):
            validate_two_gpu(dict(value,observation_stride=invalid))
    for invalid in (False,1,'0'):
        with pytest.raises(ValueError,match='sampling_phase'):
            validate_two_gpu(dict(value,sampling_phase=invalid))


def test_stride_identity_is_bound_without_rewriting_legacy_requests():
    legacy = dict(request=dict(seed=42),data_manifest_sha256='data',source_revision='upstream',adapter_source_sha256={})
    original = copy.deepcopy(legacy)
    old_hash = fingerprint(legacy)
    assert fingerprint(legacy) == old_hash and legacy == original
    assert fingerprint(dict(legacy,request=dict(seed=42,observation_stride=8))) != old_hash


def test_preparation_settings_preserve_legacy_and_bind_new_recipe_identity():
    from benchmarks.b1k2026.training.resume import preparation_options
    legacy = dict(request=dict(seed=42),data_manifest_sha256='data',source_revision='upstream',adapter_source_sha256={})
    original = copy.deepcopy(legacy)
    assert preparation_options(legacy['request']) == dict(preparation_workers=1,prefetch_shards=1)
    assert legacy == original
    parallel = dict(legacy,request=dict(seed=42,data_preparation_workers=2,data_prefetch_shards=2))
    assert preparation_options(parallel['request']) == dict(preparation_workers=2,prefetch_shards=2)
    assert fingerprint(parallel) != fingerprint(legacy)
    assert preparation_options(dict(data_preparation_workers=2)) == dict(preparation_workers=2,prefetch_shards=2)
