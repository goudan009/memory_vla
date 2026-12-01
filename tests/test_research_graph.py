import json
import tempfile
import unittest
from pathlib import Path
from workbench.experiments.research_graph import ResearchGraph, GraphConflict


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
