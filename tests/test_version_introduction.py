from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from workbench.experiments.catalog import version_introduction

class VersionIntroTest(unittest.TestCase):
    def test_exact_version_and_missing(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root / 'B1k2026/v0/v04'
            folder.mkdir(parents=True)
            (folder / 'version_intro.md').write_text('# V0.4\n公式：C=max(Cact,Cend)', encoding='utf-8')
            self.assertIn('C=max', version_introduction(root, 'V0.4')['markdown'])
            for invalid in ('V0.3', '../v04', 'V0.004', 'V1.4', None):
                self.assertIsNone(version_introduction(root, invalid))

if __name__ == '__main__':
    unittest.main()
