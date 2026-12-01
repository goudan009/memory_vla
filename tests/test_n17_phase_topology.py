"""CPU checks for resizing an additive phase and recovering all sampler streams."""
import itertools
import json
from unittest.mock import patch

import numpy as np
import pytest

from test_n17_continuation import fixture
from test_n17_additional_controls import preview, stage_fixture
from benchmarks.b1k2026.training.continuation import (
    elastic_cursor_type, phase_resume_view, restore_phase_rng)
from benchmarks.b1k2026.training.resume import resumable_type
from benchmarks.b1k2026.training.stage_submission import validate_stage_training_plan


class Native:
    def __init__(self, rank, world):
        self.seed, self.rank, self.world_size, self.epoch = 42, rank, world, 0
        self.datasets = [Shards()]

    def generate_shard_sampling_schedule(self):
        return [(0,s) for s in range(16)]

    def filter_shard_sample_schedule(self):
        return self.shard_sampling_schedule[self.rank::self.world_size]


class Shards:
    def get_shard(self, shard):
        return [(shard,i) for i in range(20)]


@pytest.mark.parametrize('old,new', [(1,2),(1,4),(2,1),(2,4),(4,1),(4,2)])
def test_resize_preserves_all_unconsumed_streams_and_exact_phase_resume(tmp_path,old,new):
    Cursor=resumable_type(Native)
    originals=[]
    for rank in range(old):
        dataset=Cursor(rank,old)
        list(itertools.islice(iter(dataset),7))
        state=dataset.state_dict()
        name=f'dataset_state_rank{rank}.json' if old>1 else 'dataset_state.json'
        (tmp_path/name).write_text(json.dumps(state))
        # Compare the union of next 16 global samples per original stream.
        originals.extend(itertools.islice(iter(dataset),16))
    Elastic=elastic_cursor_type(Cursor,old)
    actual=[]
    for rank in range(new):
        dataset=Elastic(rank,new)
        dataset.load_parent_checkpoint(tmp_path)
        per_rank=16*old//new
        iterator=iter(dataset)
        head=list(itertools.islice(iterator,3))
        saved=json.loads(json.dumps(dataset.state_dict()))
        tail=list(itertools.islice(iterator,per_rank-3))
        restored=Elastic(rank,new)
        restored.load_state_dict(saved)
        assert list(itertools.islice(iter(restored),per_rank-3))==tail
        actual.extend(head+tail)
        dataset.close();restored.close()
    assert sorted(actual)==sorted(originals)
    assert len(set(actual))==len(actual)


@pytest.mark.parametrize('gpus,micro,accum,effective', [([3],8,8,64),([1,3],4,4,32),([0,1,2,3],4,4,64)])
def test_phase_batch_and_ddp_reach_the_native_request(tmp_path,gpus,micro,accum,effective):
    manager,request,parent,identity,manifest=stage_fixture(tmp_path)
    plan=preview(manager,dict(request,gpus=gpus,microbatch=micro,
        gradient_accumulation_steps=accum,effective_batch=effective),identity)
    assert plan['batch']==dict(world_size=len(gpus),microbatch=micro,accumulation=accum,effective=effective)
    assert plan['request']['finetune']['global_batch_size']==len(gpus)*micro
    assert plan['request']['finetune']['gradient_accumulation_steps']==accum
    assert plan['request']['training']['use_ddp']==(len(gpus)>1)
    validate_stage_training_plan(plan,manifest)


@pytest.mark.parametrize('change', [dict(microbatch=0),dict(microbatch=True),
    dict(gradient_accumulation_steps=0),dict(effective_batch=63)])
def test_invalid_phase_batch_rejected(tmp_path,change):
    manager,request,parent,identity=fixture(tmp_path)
    with pytest.raises(ValueError,match='Batch|microbatch'):
        preview(manager,dict(request,**change),identity)


def test_native_resume_uses_phase_batch_without_mutating_parent(tmp_path):
    checkpoint=tmp_path/'parent'
    checkpoint.mkdir()
    (checkpoint/'trainer_state.json').write_text(json.dumps(dict(global_step=6000,train_batch_size=8)))
    (checkpoint/'optimizer.pt').write_bytes(b'original-optimizer')
    job=tmp_path/'phase';job.mkdir()
    view=phase_resume_view(job,checkpoint,4)
    assert json.loads((view/'trainer_state.json').read_text())==dict(global_step=6000,train_batch_size=4)
    assert json.loads((checkpoint/'trainer_state.json').read_text())['train_batch_size']==8
    assert (view/'optimizer.pt').resolve()==checkpoint/'optimizer.pt'


def test_rng_mapping_loads_the_saved_source_rank(tmp_path):
    import random
    import torch
    random_state=random.getstate();numpy_state=np.random.get_state();torch_state=torch.random.get_rng_state()
    try:
        for rank in range(2):
            random.seed(42+rank);np.random.seed(42+rank);torch.manual_seed(42+rank)
            torch.save(dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.random.get_rng_state()),
                tmp_path/f'rng_state_{rank}.pth')
        with patch('torch.cuda.is_available',return_value=False):
            restore_phase_rng(tmp_path,2,3)
            actual=(random.random(),np.random.rand(),torch.rand(1).item())
            restore_phase_rng(tmp_path,2,1)
            assert actual==(random.random(),np.random.rand(),torch.rand(1).item())
    finally:
        random.setstate(random_state);np.random.set_state(numpy_state);torch.random.set_rng_state(torch_state)


def test_traversal_epochs_use_original_lanes_after_shrinking():
    from benchmarks.b1k2026.training.metrics import traversal_epochs
    log='Generated 4 shards for dataset /train\nTotal steps: 80, average shard length: 20'
    def row(step,positions):
        return dict(step=step,rank=0,loss=.1,dataset_cursor=dict(epoch=0,shard=0,offset=0,
            topology=dict(parent_world=2,lanes=[dict(rank=r,epoch=0,shard=s,offset=0)
                for r,s in enumerate(positions)])))
    result=traversal_epochs([row(1,[2,1]),row(2,[2,2])],log,1,100)
    assert result['completed']==1


def test_batch_is_bound_to_phase_identity(tmp_path):
    manager,request,parent,identity,manifest=stage_fixture(tmp_path)
    plan=preview(manager,dict(request,gpus=[0,1,2,3],microbatch=4,
        gradient_accumulation_steps=4,effective_batch=64),identity)
    plan['batch']['effective']=128
    with pytest.raises(ValueError,match='recipe'):
        validate_stage_training_plan(plan,manifest)
