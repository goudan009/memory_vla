import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from workbench.mcp import isolated_tests as r
from workbench.mcp.diagnostic_catalog import resolve

class StageMotionMountTest(unittest.TestCase):
    def test_stage_inputs_bound_readonly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            view=root/"train";view.mkdir()
            (root/"data_manifest.json").write_text(json.dumps({"benchmark":"b1k2026","schema":"native-v3-split-v1","views":{"train":{"path":str(view)}}}))
            extras={n:root/n for n in ("stage_registry.json","r1pro.urdf")}
            for f in extras.values():f.write_text("fixture")
            with patch.object(r,"DATA_INPUTS",{"task40_stage_native":root,"task40_native":root}),patch.object(r,"STAGE_INPUTS",extras):
                ident=r.dataset_identity("task40_stage_native","train")
                mounts=r.dataset_mounts(ident)
                for n,p in extras.items():
                    i=mounts.index(str(p));self.assertEqual(mounts[i-1],"--ro-bind");self.assertEqual(mounts[i+1],"/inputs/"+n)
                self.assertNotIn("stage_inputs",r.dataset_identity("task40_native","train"))
                extras["stage_registry.json"].write_text("changed")
                with self.assertRaises(ValueError):r.dataset_mounts(ident)
        self.assertEqual(resolve("stage_motion_space","train")["data_id"],"task40_stage_native")
