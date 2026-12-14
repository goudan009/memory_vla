import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from workbench.resources.checkpoint_archive import APPROVED, PRESERVED_COPY, Archive, sha


class ColdArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.project = self.root/'project'
        self.archive = Archive(self.project, self.root/'cold')
        self.relative = APPROVED[0]
        self.source = self.project/self.relative
        self.source.mkdir(parents=True)
        (self.source/'optimizer.pt').write_bytes(b'full optimizer and RNG')
        (self.source/'b1k2026_training.json').write_text(json.dumps(dict(complete=True, optimizer_step=2000)))
        (self.source.parent.parent/'status.json').write_text('{"state":"complete"}')
        self.evaluation = self.source.parent/'eval/task040/eval001/video.mp4'
        self.evaluation.parent.mkdir(parents=True)
        self.evaluation.write_bytes(b'original video')

    @patch('workbench.resources.checkpoint_archive.consumers')
    def test_archive_and_restore_preserve_unique_data_and_evaluation(self, _):
        original = sha(self.source/'optimizer.pt')
        result = self.archive.publish(self.relative, self.archive.preview(self.relative))
        self.assertEqual(result['state'], 'archived')
        self.assertFalse(self.source.exists())
        self.assertEqual(self.evaluation.read_bytes(), b'original video')
        self.assertEqual(sha(self.archive.read(self.relative, 'optimizer.pt')), original)
        self.assertEqual(self.archive.restore(self.relative)['bytes'], result['bytes'])
        self.archive.restore(self.relative, preview=False)
        self.assertEqual(sha(self.source/'optimizer.pt'), original)
        self.assertTrue(Path(result['archive']).exists())

    @patch('workbench.resources.checkpoint_archive.consumers')
    def test_changed_inventory_and_symlink_never_clear_source(self, _):
        preview = self.archive.preview(self.relative)
        (self.source/'optimizer.pt').write_bytes(b'new')
        with self.assertRaisesRegex(ValueError, 'inventory changed'):
            self.archive.publish(self.relative, preview)
        (self.source/'foreign').symlink_to(self.evaluation)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            self.archive.preview(self.relative)
        self.assertTrue(self.source.exists())

    @patch('workbench.resources.checkpoint_archive.consumers')
    def test_corrupt_transfer_preserves_original(self, _):
        preview = self.archive.preview(self.relative)
        with patch('workbench.resources.checkpoint_archive.subprocess.run'):
            with self.assertRaises(ValueError):
                self.archive.publish(self.relative, preview)
        self.assertTrue((self.source/'optimizer.pt').exists())

    def test_fixed_scope_and_active_training_rejected(self):
        self.assertIn('Output/B1k2026/v0/v00/train010/step018000/checkpoint', APPROVED)
        self.assertIn('Output/B1k2026/v0/v00/train006/step012000/checkpoint', PRESERVED_COPY)
        with self.assertRaisesRegex(ValueError, 'approved'):
            self.archive.marker('Output/B1k2026/v0/v00/train010/step020000/checkpoint')
        with self.assertRaisesRegex(ValueError, 'approved'):
            self.archive.marker('Output/B1k2026/v0/v00/train008/step020000/checkpoint')
        (self.source.parent.parent/'status.json').write_text('{"state":"running"}')
        with self.assertRaisesRegex(ValueError, 'completed'):
            self.archive.preview(self.relative)

    @patch('workbench.resources.checkpoint_archive.consumers')
    def test_paused_representative_checkpoint_is_copied_without_clearing_source(self, _):
        relative = PRESERVED_COPY[0]
        source = self.project/relative
        source.mkdir(parents=True)
        (source/'optimizer.pt').write_bytes(b'paused strict-resume state')
        (source/'b1k2026_training.json').write_text(json.dumps(dict(complete=True, optimizer_step=12000)))
        (source.parent.parent/'status.json').write_text('{"state":"paused","step":12000}')

        preview = self.archive.preview(relative)
        self.assertEqual(preview['mode'], 'preserved_copy')
        result = self.archive.publish(relative, preview, preserve=True)

        self.assertEqual(result['state'], 'preserved_copy')
        self.assertTrue(result['source_retained'])
        self.assertEqual(source.joinpath('optimizer.pt').read_bytes(), b'paused strict-resume state')
        self.assertEqual(self.archive.read(relative, 'optimizer.pt').read_bytes(),
                         b'paused strict-resume state')

    @patch('workbench.resources.checkpoint_archive.consumers')
    def test_interrupted_cleanup_rechecks_both_copies_before_finishing(self, check):
        preview = self.archive.preview(self.relative)
        check.side_effect = [None, ValueError('cannot inspect own process')]
        with self.assertRaisesRegex(ValueError, 'cannot inspect'):
            self.archive.publish(self.relative, preview)
        self.assertTrue(self.source.is_dir())
        record = self.archive.list(self.relative)
        self.assertEqual(record['state'], 'verified_copy')
        cold = Path(record['archive'])/'optimizer.pt'
        saved = cold.read_bytes()
        cold.write_bytes(b'corrupt')
        check.side_effect = None
        with self.assertRaisesRegex(ValueError, 'verification failed'):
            self.archive.finish(self.relative)
        self.assertTrue(self.source.is_dir())
        cold.write_bytes(saved)
        result = self.archive.finish(self.relative)
        self.assertEqual(result['state'], 'archived')
        self.assertFalse(self.source.exists())
        self.assertEqual(self.evaluation.read_bytes(), b'original video')


if __name__ == '__main__':
    unittest.main()
