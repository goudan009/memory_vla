"""Regression for the A3-only MCP bridge and its exact artifact reader."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from benchmarks.b1k2026.simulation import task40_load_gateway as gateway
from benchmarks.b1k2026.simulation import task40_load_readback as probe


def archive(name,body=b"x",symlink=False):
    f=BytesIO()
    with tarfile.open(mode="w",fileobj=f) as out:
        m=tarfile.TarInfo(name)
        if symlink:
            m.type=tarfile.SYMTYPE
            m.linkname="/wrong"
            out.addfile(m)
        else:
            m.size=len(body)
            out.addfile(m,BytesIO(body))
    return f.getvalue()


class GatewayTest(unittest.TestCase):
    def test_archive_only_allowed_owned_regular_inputs(self):
        data=archive(gateway.SCOPE[0]+"/diag.py")
        name=gateway.SCOPE[0]+"/diag.py"
        self.assertEqual(gateway.read_archive(data),{name:hashlib.sha256(b"x").hexdigest()})
        for n,s in (("workbench/../evil",False),("workbench/outputs/x",False),
                    ("/workbench/script.py",False),("other/diag.py",False),("workbench/diag.py",True)):
            with self.subTest(n=n,s=s), self.assertRaises(ValueError):
                gateway.read_archive(archive(n,symlink=s))

    def test_receipt_trace_page_gates_identity_and_hash(self):
        job="20261220-195216-a834b2ad"
        def write(p,obj):
            p.write_text(json.dumps(obj))
        with tempfile.TemporaryDirectory() as scratch:
            root=Path(scratch)
            run=root/"outputs/benchmarks/web"/job
            run.mkdir(parents=True)
            write(run/"plan.json",{"id":job,"config":{"mode":probe.MODE}})
            write(run/"state.json",{"status":"complete"})
            trace=run/"load-readback-trace.jsonl"
            trace.write_text('{"tick":1}\n{"tick":2}\n')
            write(run/"load-readback.json",{"trace":{"file":trace.name,"sha256":probe.sha(trace),
                                                       "size":trace.stat().st_size}})
            page=gateway.trace_page(root,job,1,1)
            self.assertEqual(page["items"],[{"tick":2}])
            self.assertEqual(page["receipt_sha256"],probe.sha(run/"load-readback.json"))
            self.assertIsNone(page["next_offset"])
            for n,o,l in ((job,0,51),(job,-1,1),("../bad",0,1)):
                with self.assertRaises(ValueError):
                    gateway.trace_page(root,n,o,l)
            trace.write_text('{"tick":9}\n{"tick":2}\n')
            with self.assertRaisesRegex(ValueError,"integrity"):
                gateway.trace_page(root,job,0,50)
            write(run/"state.json",{"status":"running"})
            with self.assertRaisesRegex(ValueError,"terminal"):
                gateway.trace_page(root,job,0,50)


if __name__=="__main__":
    unittest.main()
