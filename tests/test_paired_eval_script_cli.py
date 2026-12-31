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

    def test_paired_resume_flag_is_added_only_for_explicit_resume_scenes(self):
        runner=Path(__file__).resolve().parents[1]/"benchmarks/b1k2026/evaluation/runner.py"
        args=runpy.run_path(str(runner))["paired_seed_argv"]
        expected={str(i): i-259 for i in range(301,311)}
        argv=args({"paired_instance_seeds":expected, "paired_resume_instances":[305,307,309]})
        self.assertEqual(argv[:2], ["--b1k2026-paired-instance-seeds", json.dumps(expected, sort_keys=True)])
        self.assertEqual(argv[2], "--b1k2026-paired-resume-instances")
        self.assertEqual(json.loads(argv[3]), [305,307,309])
        self.assertEqual(args({"paired_instance_seeds":expected}),
                         ["--b1k2026-paired-instance-seeds", json.dumps(expected, sort_keys=True)])
