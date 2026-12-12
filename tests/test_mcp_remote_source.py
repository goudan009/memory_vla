import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from workbench.mcp.remote_source import build,valid_source_name

class RemoteSourceTests(unittest.TestCase):
    def test_paths(self):
        for p in ("../src/x.py","src/../x.py","src/.hidden/x.py","reports/x.py","src/x.json","/src/x.py"):
            self.assertFalse(valid_source_name(p))
        self.assertTrue(valid_source_name("tests/engineering/probe.py"))
        self.assertTrue(valid_source_name("src/package/module.py"))

    def test_only_tracked_source_and_reject_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            (root/"tests/engineering").mkdir(parents=True)
            (root/"src").mkdir()
            entry="tests/engineering/probe.py"
            (root/entry).write_text("print(1)")
            (root/"src/helper.py").write_text("X=55")
            (root/"src/untracked.py").write_text("not included")
            (root/"src/config.json").write_text("{}")
            with patch("workbench.mcp.remote_source.git",return_value=entry+"\0src/helper.py\0src/config.json\0"):
                bundle=build(root,entry)
                self.assertEqual(set(bundle),{entry,"src/helper.py"})
                (root/"src/helper.py").unlink()
                (root/"src/helper.py").symlink_to("/etc/passwd")
                with self.assertRaises(ValueError):build(root,entry)
