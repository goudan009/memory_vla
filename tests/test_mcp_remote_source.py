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
            def record(name,mode="100644"):
                return mode+" "+"a"*40+" 0\t"+name+"\0"
            (root/"src/alias.py").symlink_to("/etc/passwd")
            entries=record(entry)+record("src/helper.py")+record("src/config.json")+record("src/alias.py","120000")
            with patch("workbench.mcp.remote_source.git",return_value=entries):
                bundle,omitted=build(root,entry)
                self.assertEqual(set(bundle),{entry,"src/helper.py"})
                self.assertEqual(omitted,["src/alias.py"])
                (root/"src/helper.py").unlink()
                (root/"src/helper.py").symlink_to("/etc/passwd")
                with self.assertRaises(ValueError):build(root,entry)


class LockedVendorTests(unittest.TestCase):
    def test_real_manifest_contains_exact_locked_coverage(self):
        from workbench.mcp import locked_vendor_source as vendor
        lock=vendor.read_lock(vendor.PROJECT)
        self.assertEqual(len(lock["files"]),206)
        self.assertEqual(len([n for n in lock["files"] if n.endswith(".py")]),115)
        self.assertEqual(vendor.sha((vendor.PROJECT/vendor.PATCH).read_bytes()),lock["patch_sha256"])

    def test_cached_explicit_vendor_entry_preserves_the_tracked_bundle(self):
        from workbench.mcp import locked_vendor_source as vendor
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            work=root/"detached"
            service=root/"service"
            script=vendor.VENDOR+"/gr00t/probe.py"
            (work/script).parent.mkdir(parents=True)
            (work/script).write_bytes(b"VERIFIED\n")
            (work/vendor.LOCK).touch()
            (service/script).parent.mkdir(parents=True)
            (service/script).write_bytes(b"VERIFIED\n")
            (service/script).chmod(0o644)
            (service/vendor.VENDOR/"gr00t/untracked.py").write_bytes(b"not registered\n")
            record="100644 "+"a"*40+" 0\t"+script+"\0"
            with patch("workbench.mcp.remote_source.git",return_value=record):
                old,_=build(work,script)
            lock={"files":{"gr00t/probe.py":["100644",vendor.sha(b"VERIFIED\n"),9]}}
            with patch("workbench.mcp.remote_source.git",return_value=""),patch.object(
                    vendor,"read_lock",return_value=lock),patch.object(vendor,"PROJECT",service):
                new,_=build(work,script)
                self.assertEqual(old,new)
                with self.assertRaisesRegex(ValueError,"entry absent"):
                    build(work,vendor.VENDOR+"/gr00t/untracked.py")
                (service/script).write_bytes(b"TAMPERED\n")
                with self.assertRaisesRegex(ValueError,"digest changed"):
                    build(work,script)
                (service/script).unlink()
                (service/script).symlink_to(work/script)
                with self.assertRaisesRegex(ValueError,"redirected"):
                    build(work,script)

    def test_clear_offline_preparation_error_for_missing_explicit_vendor(self):
        from workbench.mcp import locked_vendor_source as vendor
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp).resolve()
            (work/vendor.LOCK).parent.mkdir()
            (work/vendor.LOCK).touch()
            with patch("workbench.mcp.remote_source.git",return_value=""),patch.object(
                    vendor,"read_lock",return_value={"files":{}}),patch.object(vendor,"PROJECT",work):
                for entry in (vendor.VENDOR+"/gr00t/probe.py","tests/engineering/probe.py"):
                    with self.assertRaisesRegex(ValueError,"offline locked dependency installer"):
                        build(work,entry)


    def test_clean_detached_checkout_uses_only_locked_offline_historical_bytes(self):
        from workbench.mcp import locked_vendor_source as vendor
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp).resolve()
            (work/vendor.LOCK).parent.mkdir()
            (work/vendor.LOCK).touch()
            script=vendor.VENDOR+"/gr00t/probe.py"
            content=b"PINNED"
            lock={"files":{"gr00t/probe.py":["100644",vendor.sha(content),len(content)]}}
            with patch("workbench.mcp.remote_source.git",return_value=""),patch.object(
                    vendor,"read_lock",return_value=lock),patch.object(vendor,"PROJECT",work),patch.object(
                    vendor,"upstream_blobs",return_value=iter([("gr00t/probe.py",content)])) as reader:
                packed,_=build(work,script)
                self.assertEqual(packed[script]["sha256"],vendor.sha(content))
                reader.assert_called_once_with(work,lock["files"],revision=vendor.HISTORICAL_TREE)
            with patch.object(vendor,"upstream_blobs",return_value=iter([("gr00t/probe.py",b"TAMPER")])):
                with self.assertRaisesRegex(ValueError,"not available offline"):
                    vendor.historical_python_payloads(work,lock)
