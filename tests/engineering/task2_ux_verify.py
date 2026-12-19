"""Temporary isolated verifier for task 2 (Node check + unit logic + Firefox regression)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def _run(name: str, cmd: list[str], cwd: Path, timeout: int = 180) -> dict:
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        return {
            "name": name,
            "cmd": cmd,
            "returncode": proc.returncode,
            "elapsed_s": round(time.monotonic() - start, 2),
            "stdout_tail": (proc.stdout or "")[-4000:],
            "stderr_tail": (proc.stderr or "")[-4000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "name": name,
            "cmd": cmd,
            "returncode": -1,
            "elapsed_s": round(time.monotonic() - start, 2),
            "stdout_tail": str(exc.stdout or "")[-2000:],
            "stderr_tail": f"TIMEOUT after {timeout}s\n" + str(exc.stderr or "")[-2000:],
        }


def main() -> int:
    source = Path("/source").resolve()
    out_dir = Path(os.environ["MEMORY_VLA_RESULT_DIR"])
    node = shutil.which("node") or "/usr/bin/node"
    py = shutil.which("python3") or sys.executable

    results = [
        _run("node_check_test", [node, "--check", "tests/test_workbench_eval_inference_ux.cjs"], source, 30),
        _run("node_check_uw_js", [node, "--check", "workbench/ui/unified_workbench.js"], source, 30),
        _run("node_ux_test", [node, "tests/test_workbench_eval_inference_ux.cjs"], source, 30),
        _run(
            "firefox_experiment_browser",
            [py, "tests/experiment_management_browser.py"],
            source,
            240,
        ),
    ]

    summary = {
        "ok": all(r["returncode"] == 0 for r in results),
        "results": [
            {k: v for k, v in r.items() if k not in ("stdout_tail", "stderr_tail")}
            for r in results
        ],
    }
    report_lines = [json.dumps(summary, ensure_ascii=False, indent=2), ""]
    for r in results:
        report_lines.append(f"=== {r['name']} (rc={r['returncode']}, {r['elapsed_s']}s) ===")
        if r["stdout_tail"]:
            report_lines.append("STDOUT:\n" + r["stdout_tail"])
        if r["stderr_tail"]:
            report_lines.append("STDERR:\n" + r["stderr_tail"])
    report_text = "\n".join(report_lines)
    # Cap artifact at 15.8 KiB.
    data = report_text.encode("utf-8")
    if len(data) > 15800:
        report_text = data[-15800:].decode("utf-8", errors="ignore")
    (out_dir / "report.txt").write_text(report_text, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
