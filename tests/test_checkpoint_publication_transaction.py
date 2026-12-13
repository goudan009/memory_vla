"""Filesystem-only regression tests for the native checkpoint publication boundary."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.b1k2026.training import worker


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.job = Path(self.temp.name)
        self.raw = self.job / 'native' / 'checkpoint-10000'
        self.raw.mkdir(parents=True)
        (self.raw / 'optimizer.pt').write_bytes(b'optimizer-state')
        self.identity = dict(optimizer_step=10000, checkpoint_sha256='a'*64, complete=True)
        self.manifest = dict(optimizer_step=10000, checkpoint_sha256='a'*64)
        self.canonical = self.job / 'step010000' / 'checkpoint'

    def test_success_publishes_manifest_identity_and_index(self):
        self.assertEqual(worker.publish_checkpoint_files(self.job, self.raw, self.identity, self.manifest), self.canonical)
        self.assertTrue(self.raw.is_symlink())
        self.assertEqual(self.raw.resolve(), self.canonical)
        self.assertEqual(json.loads((self.canonical/'checkpoint_manifest.json').read_text()), self.manifest)
        self.assertEqual(json.loads((self.canonical/'b1k2026_training.json').read_text()), self.identity)
        self.assertEqual(json.loads((self.job/'checkpoint_index.json').read_text())['checkpoint'], str(self.canonical))
        self.assertEqual((self.canonical/'optimizer.pt').read_bytes(), b'optimizer-state')

    def test_manifest_failure_leaves_native_unpublished(self):
        original = worker.write_json
        def fail_manifest(path, value):
            if path.name == 'checkpoint_manifest.json':
                raise OSError('simulated manifest write failure')
            return original(path, value)
        with patch.object(worker, 'write_json', side_effect=fail_manifest):
            with self.assertRaises(OSError):
                worker.publish_checkpoint_files(self.job, self.raw, self.identity, self.manifest)
        self.assertFalse(self.canonical.exists())
        self.assertTrue((self.raw/'optimizer.pt').is_file())
        self.assertFalse((self.job/'checkpoint_index.json').exists())

    def test_index_failure_leaves_complete_canonical_metadata(self):
        original = worker.write_json
        def fail_index(path, value):
            if path.name == 'checkpoint_index.json':
                raise OSError('simulated index write failure')
            return original(path, value)
        with patch.object(worker, 'write_json', side_effect=fail_index):
            with self.assertRaises(OSError):
                worker.publish_checkpoint_files(self.job, self.raw, self.identity, self.manifest)
        self.assertTrue((self.canonical/'checkpoint_manifest.json').is_file())
        self.assertTrue((self.canonical/'b1k2026_training.json').is_file())
        self.assertTrue((self.canonical/'optimizer.pt').is_file())
        self.assertFalse((self.job/'checkpoint_index.json').exists())
        receipt = worker.checkpoint_publication_failure(self.job, 10000, OSError('index failed'))
        self.assertTrue(receipt['canonical_manifest_present'])
        self.assertFalse(receipt['recovery_verified'])

    def test_never_overwrites_existing_checkpoint(self):
        self.canonical.mkdir(parents=True)
        (self.canonical/'unique').write_text('preserve')
        with self.assertRaises(ValueError):
            worker.publish_checkpoint_files(self.job, self.raw, self.identity, self.manifest)
        self.assertEqual((self.canonical/'unique').read_text(), 'preserve')
        self.assertTrue((self.raw/'optimizer.pt').is_file())

    def test_inconsistent_manifest_rejected(self):
        with self.assertRaises(ValueError):
            worker.publish_checkpoint_files(self.job, self.raw, self.identity, dict(self.manifest, optimizer_step=9999))
        self.assertTrue(self.raw.is_dir())
        self.assertFalse(self.canonical.exists())

    def test_unpublished_failure_receipt_does_not_claim_recovery(self):
        receipt = worker.checkpoint_publication_failure(self.job, 10000, ValueError('bad bounds'))
        self.assertTrue(receipt['native_directory_present'])
        self.assertFalse(receipt['canonical_directory_present'])
        self.assertFalse(receipt['recovery_verified'])
        self.assertEqual(json.loads((self.job/'publication-failure-step010000.json').read_text()), receipt)


    def test_derived_report_failure_preserves_raw_evidence(self):
        raw = self.job/'metrics.jsonl'
        raw.write_text('{"step": 10000}\n')
        with patch.object(worker, 'archive_training_metrics', side_effect=OSError('simulated export error')):
            self.assertFalse(worker.archive_training_metrics_safely(self.job, [{'step':10000}]))
        self.assertEqual(raw.read_text(), '{"step": 10000}\n')
        warning = json.loads((self.job/'metrics_archive_warning.json').read_text())
        self.assertEqual(warning['step'], 10000)
        self.assertTrue(warning['raw_metrics_preserved'])
        with patch.object(worker, 'archive_training_metrics'):
            self.assertTrue(worker.archive_training_metrics_safely(self.job, [{'step':10000}]))
        self.assertFalse((self.job/'metrics_archive_warning.json').exists())


if __name__ == '__main__':
    unittest.main()
