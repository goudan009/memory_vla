import os
import subprocess
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'evaluation/scripts'))
from workbench_annotations import AnnotationStore, episode_keys
from workbench.artifacts.annotations import AnnotationStore as CanonicalAnnotationStore


def test_legacy_store_import_is_the_canonical_workbench_implementation():
    assert AnnotationStore is CanonicalAnnotationStore


def test_legacy_import_shims_work_with_only_the_old_pythonpath(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(repository / 'evaluation/scripts')
    subprocess.run(
        [sys.executable, '-c',
         'from checkpoint_notes import CheckpointNotes; '
         'from workbench_annotations import AnnotationStore; '
         'from workbench.artifacts.annotations import AnnotationStore as Canonical; '
         'assert AnnotationStore is Canonical; assert CheckpointNotes.__name__ == "CheckpointNotes"'],
        cwd=tmp_path, env=environment, check=True, capture_output=True, text=True)

def test_isolation_persistence_and_clear(tmp_path):
    path = tmp_path/'notes.json'
    store = AnnotationStore(path)
    value = dict(notes='观察', stage='接近', cause='阶段决策', reason='重复动作')
    keys = {'json/radio_319_0.json'}
    key = next(iter(keys))
    store.save('b1k2026', 'run', keys, key, value)
    assert AnnotationStore(path).read('b1k2026','run',keys)[key]['notes'] == '观察'
    assert store.read('libero','run',keys) == {}
    assert store.read('b1k2026','other',keys) == {}
    with pytest.raises(ValueError):
        store.save('b1k2026','run',keys,'missing',value)
    store.save('b1k2026','run',keys,key,{k:'' for k in value})
    assert store.read('b1k2026','run',keys) == {}

def test_episode_keys_are_native_ids():
    class Launch:
        def snapshot(self):
            return [{'id':'a','kind':'b1k2026_websocket','native_episode_keys':['json/a.json']}]
    class Bench:
        def detail(self, request):
            return {'job': {'kind':'libero_eval'}, 'reports':[{'data':{'type':'libero_eval','episodes':[{'task':1,'trial':2,'initial_state_index':3}]}}]}
    assert episode_keys('b1k2026','a',Launch(),Bench()) == {'json/a.json'}
    assert episode_keys('libero','b',Launch(),Bench()) == {'task:1:trial:2:initial:3'}
    with pytest.raises(ValueError):
        episode_keys('b1k2026','b',Launch(),Bench())


def test_stage_annotation_keys_use_terminal_unit_ids():
    class Launch:
        def snapshot(self):
            return [{"id": "a", "kind": "b1k2026_websocket",
                     "stage_protocol": "diagnostic-stage-v1",
                     "stage_records": [{"unit_id": "unit-1"}],
                     "native_episode_keys": ["unrelated"]}]
    assert episode_keys("b1k2026", "a", Launch(), None) == {"unit-1"}
