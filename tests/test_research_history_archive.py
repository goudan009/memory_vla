import json
from pathlib import Path
import pytest
from workbench.experiments.research_graph import ResearchGraph, GraphConflict

def test_history_migration(tmp_path):
    root = Path(__file__).resolve().parents[1] / 'Output/B1k2026/engineering'
    defaults = json.loads((root / 'graph_defaults.json').read_text())
    history = json.loads((root / 'graph_history_20261213.json').read_text())
    default_path = tmp_path / 'graph_defaults.json'
    default_path.write_text(json.dumps(defaults))
    (tmp_path / 'graph_history_20261213.json').write_text(json.dumps(history))
    original = json.loads(json.dumps(defaults))
    original['revision'] = 8
    original['comparisons'][0]['conclusion'] = '用户手动结论'
    original['styles'][0]['note'] = '保留用户备注'
    graph_path = tmp_path / 'graph.json'
    graph_path.write_text(json.dumps(original))
    store = ResearchGraph(graph_path, default_path)
    migrated = store.read()
    assert migrated['revision'] == 9
    assert migrated['history_archive_version'] == 1
    assert migrated['items'] == original['items']
    assert migrated['links'] == original['links']
    assert migrated['styles'] == original['styles']
    assert migrated['comparisons'][-1]['conclusion'] == '用户手动结论'
    assert len(migrated['comparisons']) == len(history['comparisons']) + 1
    assert store.read() == migrated
    assert json.loads(graph_path.read_text()) == migrated
    with pytest.raises(GraphConflict):
        store.save(original)
    migrated['comparisons'].pop(0)
    migrated.pop('history_archive_version')
    saved = store.save(migrated)
    assert store.read() == saved
    assert saved['history_archive_version'] == 1
    assert len(saved['comparisons']) == len(history['comparisons'])

def test_history_exact_ids():
    root = Path(__file__).resolve().parents[1] / 'Output/B1k2026/engineering'
    archive = json.loads((root / 'graph_history_20261213.json').read_text())
    ResearchGraph.validate(dict(revision=0, items=[], links=[], styles=[], comparisons=archive['comparisons']))
    ids = {json.loads(m['record'])[2] for g in archive['comparisons'] for m in g['members'] if json.loads(m['record'])[0] == 'eval'}
    assert len(ids) == archive['evaluation_count'] == 98
    old = next(g for g in archive['comparisons'] if g['id'] == 'cmp-history-07')
    assert all(json.loads(m['record'])[0] == 'eval' for m in old['members'])
    assert 'd8829542a518' in ids
