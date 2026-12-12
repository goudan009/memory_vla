"""CPU-only contract tests for the official modality artifact."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.b1k2026.data.audit import modality_metadata, official_modality_source


class OfficialModalityTests(unittest.TestCase):
    def test_preserves_exact_upstream_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / 'examples/b1k/r1pro.json'
            file.parent.mkdir(parents=True)
            payload = (json.dumps(modality_metadata(), indent=4) + '\n').encode()
            file.write_bytes(payload)
            blob = hashlib.sha1(("blob %d\0" % len(payload)).encode() + payload).hexdigest()
            identity = dict(root=tmp, revision='fixture', verified_files={'examples/b1k/r1pro.json': blob})
            with patch('benchmarks.b1k2026.data.audit.inspect_upstream', return_value=identity) as verify:
                observed, actual = official_modality_source(root)
                verify.assert_called_once_with(root)
                self.assertEqual(observed, identity)
                self.assertEqual(actual, payload)
                file.write_bytes(payload + b' ')
                with self.assertRaisesRegex(ValueError, 'changed after'):
                    official_modality_source(root)

    def test_rejects_changed_physical_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / 'examples/b1k/r1pro.json'
            file.parent.mkdir(parents=True)
            metadata = modality_metadata()
            metadata['action']['torso']['end'] = 8
            payload = json.dumps(metadata).encode()
            file.write_bytes(payload)
            blob = hashlib.sha1(("blob %d\0" % len(payload)).encode() + payload).hexdigest()
            identity = dict(root=tmp, revision='fixture', verified_files={'examples/b1k/r1pro.json': blob})
            with patch('benchmarks.b1k2026.data.audit.inspect_upstream', return_value=identity):
                with self.assertRaisesRegex(ValueError, 'physical contract'):
                    official_modality_source(root)


if __name__ == '__main__':
    unittest.main()
