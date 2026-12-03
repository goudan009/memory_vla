import json
from datetime import datetime, timezone
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from workbench.experiments.engineering_catalog import engineering_catalog, REGISTRY, agent_activity
from workbench.experiments.research_graph import ResearchGraph


class EngineeringCatalogTest(unittest.TestCase):
    def test_registry_read_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / REGISTRY).parent.mkdir(parents=True)
            (root / "proof.md").write_text("evidence")
            row = dict(eng_id="eng001", legacy_run_id="legacy", report="proof.md", purpose="检查训练速度")
            (root / REGISTRY).write_text(json.dumps(dict(schema="b1k2026-engineering-registry-v1", records=[row])))
            self.assertEqual(engineering_catalog(root)["jobs"][0]["eng_id"], "eng001")
            self.assertEqual(engineering_catalog(root, "eng001")["report"], "evidence")
            with self.assertRaises(ValueError):
                engineering_catalog(root, "unknown")

    def test_graph_engineering_scope(self):
        topic = dict(id="rg-eng", kind="topic", parent=json.dumps(["engineering","b1k2026"]), scope="b1k2026", title="工程验收", note="检查训练是否正常", color=2, status="待验证", conclusion="")
        scheme = dict(topic, id="rg-scheme", kind="scheme", parent="rg-eng")
        ResearchGraph.validate(dict(revision=0, items=[topic,scheme], links=[dict(scope="b1k2026", record=json.dumps(["engineering_run","b1k2026","eng001"]), scheme="rg-scheme")], styles=[]))

    def test_optional_agent_activity(self):
        now = datetime(2026, 12, 3, 1, tzinfo=timezone.utc)
        item = dict(status='in_progress', agent_session='fixture', agent_updated_at='2026-12-03T00:45:00Z')
        self.assertTrue(agent_activity(item, now)['fresh'])
        for stamp in ('2026-12-03T00:00:00Z', '2026-12-03T02:00:00Z', '2026-12-03T00:45:00', 'bad', None):
            self.assertFalse(agent_activity(dict(item, agent_updated_at=stamp), now)['fresh'])
        for state in ('complete', 'failed', 'paused', 'blocked', 'partial'):
            self.assertIsNone(agent_activity(dict(item, status=state), now))
        self.assertIsNone(agent_activity(dict(status='running'), now))

    def test_catalog_activity_preserves_history_and_recomputes_untrusted_flags(self):
        now = datetime(2026, 12, 3, 1, tzinfo=timezone.utc)
        states = ['running', 'testing', 'complete', 'blocked', 'running', 'partial', 'queued']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / REGISTRY).parent.mkdir(parents=True)
            (root / 'proof.md').write_text('evidence')
            records = [dict(eng_id=f'eng{i:03d}', report='proof.md', status=state,
                            agent_session=f'session-{i}', agent_updated_at='2026-12-03T00:45:00Z',
                            agent_activity=dict(fresh=True, session='forged'))
                       for i, state in enumerate(states, 1)]
            records[1]['agent_updated_at'] = '2026-12-03T00:00:00Z'
            records[4].pop('agent_session')
            before = json.dumps(dict(schema='b1k2026-engineering-registry-v1', records=records))
            (root / REGISTRY).write_text(before)
            with patch('workbench.experiments.engineering_catalog.datetime', wraps=datetime) as clock:
                clock.now.return_value = now
                rows = engineering_catalog(root)['jobs']
            self.assertTrue(rows[0]['agent_activity']['fresh'])
            self.assertEqual(rows[0]['agent_activity']['session'], 'session-1')
            self.assertFalse(rows[1]['agent_activity']['fresh'])
            for row in rows[2:]:
                self.assertNotIn('agent_activity', row)
            for source, row in zip(records, rows):
                self.assertEqual(source['status'], row['status'])
                self.assertEqual(source.get('agent_session'), row.get('agent_session'))
            self.assertEqual((root / REGISTRY).read_text(), before)
