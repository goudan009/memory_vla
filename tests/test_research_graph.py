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
