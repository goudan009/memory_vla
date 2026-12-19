import json
from pathlib import Path
import runpy
import unittest


class PairedEvalScriptCLITest(unittest.TestCase):
    def test_paired_seed_flag_when_loaded_as_a_direct_script(self):
        runner=Path(__file__).resolve().parents[1]/"benchmarks/b1k2026/evaluation/runner.py"
        namespace=runpy.run_path(str(runner))
        self.assertEqual(namespace["__package__"],"")
        args=namespace["paired_seed_argv"]
        expected={str(i): i-259 for i in range(301,311)}
        self.assertEqual(args({}),[])
        option,raw=args({"paired_instance_seeds":expected})
        self.assertEqual(option,"--b1k2026-paired-instance-seeds")
        self.assertEqual(json.loads(raw),expected)
