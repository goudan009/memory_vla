import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.b1k2026.evaluation.parallel_specs import (
    materialize_parallel_specs,
    read_parallel_specs_file,
)


class NativeParallelSpecsTransportTests(unittest.TestCase):
    def test_oversized_argv_is_materialized_without_changing_any_spec(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            runner = output / "run_v12_b1k2026.py"
            specs = [
                {"instance": i, "output": str(output / str(i)),
                 "serve_spec": {"checkpoint_sha256": "a" * 64},
                 "eval_spec": {"stage_plan": {"trace": "开门" * 11300, "seed": i + 42}}}
                for i in range(2)
            ]
            raw = json.dumps(specs, ensure_ascii=False)
            self.assertGreater(len(raw.encode("utf-8")), 131072)
            prepared = ["/usr/bin/python3", "-u", str(runner), "--parallel-specs", raw, "--output", str(output)]
            self.assertEqual(list(output.iterdir()), [])
            argv = materialize_parallel_specs(prepared, output, runner)
            self.assertEqual(prepared[3:5], ["--parallel-specs", raw])
            self.assertEqual(argv[3], "--parallel-specs-file")
            self.assertLess(max(len(arg.encode("utf-8")) for arg in argv), 4096)
            path = Path(argv[4])
            self.assertEqual(path.read_bytes(), raw.encode("utf-8"))
            self.assertEqual(read_parallel_specs_file(path, output), specs)
            self.assertEqual(materialize_parallel_specs(prepared, output, runner), argv)
            self.assertEqual(list(output.iterdir()), [path])
            with self.assertRaisesRegex(ValueError, "outside"):
                read_parallel_specs_file(path, output / "other_job")
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "digest"):
                read_parallel_specs_file(path, output)
            path.unlink()
            redirected = output / "redirected"
            redirected.write_text(raw)
            path.symlink_to(redirected)
            with self.assertRaisesRegex(ValueError, "unable to open"):
                read_parallel_specs_file(path, output)

    def test_inline_single_worker_and_other_runners_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            runner = output / "run_v12_b1k2026.py"
            single = ["python3", "-u", str(runner), "--eval-spec", "{}", "--output", str(output)]
            unrelated = ["python3", "-u", str(output / "other.py"), "--parallel-specs", "[]"]
            self.assertEqual(materialize_parallel_specs(single, output, runner), single)
            self.assertEqual(materialize_parallel_specs(unrelated, output, runner), unrelated)
            self.assertEqual(list(output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
