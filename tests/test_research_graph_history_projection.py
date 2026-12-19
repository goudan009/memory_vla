import json
from pathlib import Path

from workbench.experiments.research_graph import ResearchGraph
from workbench.experiments.research_graph_history import project_history, read_history


ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = ROOT / 'Output/B1k2026/engineering/graph_defaults.json'
OLD = '3c7ab21e8da0'
RUN = 'b1k2026__v0__v02__train005'
GROUP = 'cmp-history-07'


def _plans(job_id=OLD, state='failed'):
    return [{'run': RUN, 'items': {'20000': {'evaluation_id': job_id, 'state': state, 'step': 20000}}}]


def _row(value, job_id=OLD):
    return next(row for row in value['members'] if json.loads(row['record'])[-1] == job_id)


def test_known_missing_native_id_retains_exact_schedule_not_archived_score(tmp_path):
    store = ResearchGraph(tmp_path / 'graph.json', DEFAULTS)
    value = read_history(store, GROUP, _plans())
    assert value['archive_conclusion'] is True
    row = _row(value)
    assert row['state'] == 'schedule_only' and '调度记录为失败' in row['message']
    assert row['source'] == {'type': 'schedule', 'state': 'failed',
                             'label': 'V0.2 · Train005 · 20,000 步',
                             'archive_path': 'v0/v02/train005/step020000/eval/task040/eval001'}
    assert '0/10' not in json.dumps(value)
    assert _row(value, 'b0ded3c75cd8')['state'] == 'archive_reference'
    assert not store.path.exists(), 'GET history must not persist a graph migration'


def test_same_step_without_exact_evaluation_and_nonfinal_receipts_do_not_resolve(tmp_path):
    store = ResearchGraph(tmp_path / 'graph.json', DEFAULTS)
    similar = read_history(store, GROUP, _plans('same-step-different-id'))
    assert _row(similar)['state'] == 'archive_reference'
    assert _row(similar)['source']['type'] == 'archive'
    assert _row(read_history(store, GROUP, _plans(state='queued')))['state'] == 'unverified'
    assert _row(read_history(store, GROUP))['state'] == 'unverified'
    assert _row(read_history(store, GROUP, _plans() + _plans()))['state'] == 'unverified'


def test_scope_and_group_edits_do_not_borrow_archive_metadata(tmp_path):
    store = ResearchGraph(tmp_path / 'graph.json', DEFAULTS)
    graph = store.read(persist_history_migration=False)
    archive = json.loads(store.history_path.read_text())
    group = next(g for g in graph['comparisons'] if g['id'] == GROUP)
    group['conclusion'] = '作者手工说明'
    assert not project_history(graph, archive, GROUP, [])['archive_conclusion']
    group['scope'] = 'libero'
    row = _row(project_history(graph, archive, GROUP, _plans()))
    assert row['state'] == 'unavailable' and 'source' not in row
    assert project_history(graph, archive, 'cmp-absent', []) is None
