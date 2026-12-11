import json
import tempfile
import unittest
from pathlib import Path
from workbench.experiments.research_graph import ResearchGraph, GraphConflict, training_notes_view


class ResearchGraphTest(unittest.TestCase):
    def test_atomic_revision_and_invalid_links(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ResearchGraph(Path(directory) / 'graph.json')
            value = store.read()
            topic = dict(id='rg-topic', kind='topic', parent=json.dumps(['version','V0.0']),
                         scope='b1k2026', title='采样', note='', color=0, status='待验证', conclusion='')
            scheme = dict(topic, id='rg-scheme', kind='scheme', parent='rg-topic')
            value['items'] = [topic, scheme]
            value['links'] = [dict(scope='b1k2026',record=json.dumps(['train','a100','run','arm']),scheme='rg-scheme')]
            saved = store.save(value)
            self.assertEqual(saved['revision'], 1)
            self.assertEqual(store.read(), saved)
            with self.assertRaises(GraphConflict):
                store.save(value)
            saved['links'].append(dict(saved['links'][0]))
            with self.assertRaises(ValueError):
                store.save(saved)
            self.assertEqual(store.read()['revision'], 1)

    def test_metadata_only(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ResearchGraph(Path(directory) / 'graph.json')
            value = store.read()
            value['styles'] = [dict(scope='all',record='../../checkpoint',color=0,note='bad')]
            with self.assertRaises(ValueError):
                store.save(value)
            self.assertFalse(store.path.exists())

    def test_training_note_view_is_metadata_only_and_device_scoped(self):
        record = json.dumps(['train','a100','run','baseline'], separators=(',', ':'))
        graph = {'styles': [dict(scope='b1k2026', record=record, color=0, note='新备注', note_set=True)]}
        job = dict(run='run', arm='baseline', benchmark='b1k2026', notes='启动记录')
        value = {'jobs': [job, dict(job, run='other')]}
        view = training_notes_view(value, graph, 'a100')
        self.assertEqual(view['jobs'][0]['experiment_note'], '新备注')
        self.assertEqual(view['jobs'][0]['notes'], '启动记录')
        self.assertNotIn('experiment_note', job)
        self.assertNotIn('experiment_note', view['jobs'][1])
        self.assertNotIn('experiment_note', training_notes_view({'job': job}, graph, 'local')['job'])
        graph['styles'][0].update(note='', note_set=True)
        self.assertEqual(training_notes_view({'job': job}, graph, 'a100')['job']['experiment_note'], '')
        del graph['styles'][0]['note_set']
        self.assertNotIn('experiment_note', training_notes_view({'job': job}, graph, 'a100')['job'])
        with tempfile.TemporaryDirectory() as directory:
            store = ResearchGraph(Path(directory) / 'graph.json')
            data = store.read()
            data['styles'] = [dict(graph['styles'][0], note_set=True)]
            self.assertEqual(store.save(data)['styles'][0]['note_set'], True)


    def test_comparison_migration_preserves_existing_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            default=root/'defaults.json'
            graph=root/'graph.json'
            record=json.dumps(['train','a100','run','baseline'],separators=(',',':'))
            member=dict(record=record,role='对照组',note='same real training')
            def group(key):
                return dict(id=key,scope='b1k2026',title=key,kind='research',
                    purpose='test',variable='FK',protocol='paired',metrics='error',
                    conclusion='',members=[dict(member)])
            original=dict(revision=4,items=[],links=[],styles=[
                dict(scope='b1k2026',record=record,color=0,note='用户原备注')])
            graph.write_text(json.dumps(original))
            default.write_text(json.dumps(dict(revision=0,items=[],links=[],styles=[],
                comparisons=[group('cmp-1'),group('cmp-2')])))
            store=ResearchGraph(graph,default)
            migrated=store.read()
            self.assertEqual(migrated['revision'],4)
            self.assertEqual(migrated['styles'],original['styles'])
            self.assertEqual(len(migrated['comparisons']),2)
            self.assertEqual(json.loads(graph.read_text()),original)
            legacy=dict(migrated);legacy.pop('comparisons')
            saved=store.save(legacy)
            self.assertEqual(saved['revision'],5)
            self.assertEqual(saved['comparisons'],migrated['comparisons'])
            self.assertEqual(store.read(),saved)
            with self.assertRaises(GraphConflict):
                store.save(migrated)
            saved['comparisons'][0]['members'].append(dict(member))
            with self.assertRaises(ValueError):
                store.save(saved)
            self.assertEqual(store.read()['revision'],5)

    def test_bundled_comparisons_have_valid_references(self):
        root=Path(__file__).resolve().parents[1]
        value=json.loads((root/'Output/B1k2026/engineering/graph_defaults.json').read_text())
        ResearchGraph.validate(value)
        groups=value['comparisons']
        self.assertGreaterEqual(len(groups),6)
        fk=next(g for g in groups if g['id']=='cmp-003')
        ids=[json.loads(m['record'])[2] for m in fk['members']]
        self.assertEqual(ids,['b1k2026__v0__v00__train011','b1k2026__v0__v02__train005'])
