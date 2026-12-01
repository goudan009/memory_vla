"""Single-GPU stage scheduling and valid-unit continuation, without physics."""
import copy
import json
from pathlib import Path

from benchmarks.b1k2026.evaluation.stage_artifacts import read_stage_artifact, write_stage_artifact
from benchmarks.b1k2026.evaluation.stage_job import execute_stage_plan
from test_b1k2026_stage_runner import FixtureBackend


class RestoringBackend(FixtureBackend):
    def restore(self, ref):
        super().restore(ref)
        self.ticks = 0


def unit(uid, seed):
    return dict(unit_id=uid, source_episode_id=8180, state_ref='snapshot', execution='independent',
        stages=[dict(stage_id='door', occurrence_id='door', goal_ref='door', prompt='task')],
        budgets={'door': 4}, hold_steps=1, seed=seed, attempt=1)


def test_dual_summary_reads_both_isolated_children_and_counts_ten_valid(tmp_path):
    children, units = [], []
    for slot in range(2):
        child = dict(protocol='diagnostic-stage-v1', valid_unit_budget=True,
            units=[unit(f'env{slot+1:02d}-r{r}', 42+slot+2*r) for r in range(5)])
        folder = tmp_path/f'env{slot+1:02d}'
        folder.mkdir()
        execute_stage_plan(folder, child, RestoringBackend({'door': 2}),
            initialize_unit=lambda _: None, finalize_unit=lambda _: None)
        children.append(dict(output=folder.name, plan=child))
        units += copy.deepcopy(child['units'])
    parent = dict(protocol='diagnostic-stage-v1', valid_unit_budget=True, units=units, environments=children)
    payload = read_stage_artifact(tmp_path, parent, include_records=True)
    assert payload is not None
    assert payload['summary']['remaining_units'] == 0
    assert payload['summary']['units'][0]['valid'] == 10
    assert sorted(r['seed'] for r in payload['records']) == list(range(42,52))


def test_invalid_resume_retries_same_logical_unit_preserves_attempt_and_valid_once(tmp_path):
    plan = dict(protocol='diagnostic-stage-v1', valid_unit_budget=True, units=[unit('r1',42),unit('r2',43)])
    bad = FixtureBackend({'door': 2})
    bad.precondition = lambda _: False
    first = execute_stage_plan(tmp_path, plan, bad, initialize_unit=lambda _: None, finalize_unit=lambda _: None)
    assert first['remaining_units'] == 2
    starts = []
    result = execute_stage_plan(tmp_path, plan, RestoringBackend({'door':2}),
        initialize_unit=lambda u: starts.append((u['unit_id'],u['attempt'])), finalize_unit=lambda _: None)
    assert starts == [('r1',2),('r2',2)]
    assert result['remaining_units'] == 0
    assert result['units'][0]['valid'] == 2
    assert result['invalid_attempts'] == 2
    sealed = (tmp_path/'stage_diagnostics.json').read_bytes()
    execute_stage_plan(tmp_path, plan, FixtureBackend({'door':2}),
        initialize_unit=lambda _: (_ for _ in ()).throw(AssertionError('already valid')), finalize_unit=lambda _: None)
    assert (tmp_path/'stage_diagnostics.json').read_bytes() == sealed


def test_dual_ten_unit_pause_resumes_only_remaining_and_preserves_sealed_units(tmp_path):
    children, units = [], []
    for slot in range(2):
        child = dict(protocol='diagnostic-stage-v1', valid_unit_budget=True,
            units=[unit(f'env{slot+1:02d}-r{r}',42+slot+2*r) for r in range(5)])
        folder = tmp_path/f'env{slot+1:02d}'
        folder.mkdir()
        starts = []
        execute_stage_plan(folder, child, RestoringBackend({'door':2}),
            initialize_unit=lambda u: starts.append(u['unit_id']), finalize_unit=lambda _: None,
            cancelled=lambda: len(starts) == slot+1)
        children.append(dict(output=folder.name,plan=child))
        units += copy.deepcopy(child['units'])
    parent = dict(protocol='diagnostic-stage-v1',valid_unit_budget=True,units=units,environments=children)
    before = read_stage_artifact(tmp_path,parent,include_records=True)
    assert before['summary']['remaining_units'] == 7
    starts = []
    for child in children:
        execute_stage_plan(tmp_path/child['output'],child['plan'],RestoringBackend({'door':2}),
            initialize_unit=lambda u: starts.append(u['unit_id']),finalize_unit=lambda _: None)
    after = read_stage_artifact(tmp_path,parent,include_records=True)
    assert len(starts) == 7
    assert after['summary']['remaining_units'] == 0
    by_id = {r['unit_id']:r for r in after['records']}
    assert all(by_id[r['unit_id']] == r for r in before['records'])


def test_stage_gpu_preflight_uses_one_real_device_memory(monkeypatch):
    import pytest
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    monkeypatch.setattr('workbench.jobs.benchmarks.local_gpus',lambda: [dict(index=1,free_mb=23000)])
    with pytest.raises(ValueError,match='capacity'):
        B1K2026EvaluationMixin._stage_gpu_preflight(1,2)
    monkeypatch.setattr('workbench.jobs.benchmarks.local_gpus',lambda: [dict(index=1,uuid='realGPU',free_mb=35000)])
    assert B1K2026EvaluationMixin._stage_gpu_preflight(1,2)['uuid'] == 'realGPU'
