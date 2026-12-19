"""Temporary isolated verifier for task 2 (Node check + unit logic + Firefox regression)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time


def _run(name: str, cmd: list[str], cwd: Path, timeout: int = 180, env_extra: dict | None = None) -> dict:
    start = time.monotonic()
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if env_extra:
        env.update(env_extra)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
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


def _make_which_shim(bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "which"
    shim.write_text(
        "#!/bin/sh\n"
        "target=\"$1\"\n"
        "IFS=':'\n"
        "for d in $PATH; do\n"
        "  if [ -n \"$d\" ] && [ -x \"$d/$target\" ] && [ ! -d \"$d/$target\" ]; then\n"
        "    printf '%s\\n' \"$d/$target\"\n"
        "    exit 0\n"
        "  fi\n"
        "done\n"
        "exit 1\n",
        encoding="utf-8",
    )
    shim.chmod(shim.stat().st_mode | stat.S_IEXEC)


def main() -> int:
    source = Path("/source").resolve()
    out_dir = Path(os.environ["MEMORY_VLA_RESULT_DIR"])
    node = shutil.which("node") or "/usr/bin/node"
    py = shutil.which("python3") or sys.executable
    firefox = shutil.which("firefox") or "/usr/bin/firefox"

    ff_wrapper = ""
    try:
        ff_wrapper = Path(firefox).read_text(encoding="utf-8", errors="replace")[:1500]
    except Exception as exc:
        ff_wrapper = f"READ_ERR: {exc}"

    with tempfile.TemporaryDirectory(prefix="ff-home-") as ff_home:
        shim_dir = Path(ff_home) / "bin"
        _make_which_shim(shim_dir)
        ff_env = {
            "HOME": ff_home,
            "XDG_RUNTIME_DIR": ff_home,
            "TMPDIR": ff_home,
            "MOZ_HEADLESS": "1",
            "PATH": f"{shim_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        }

        results = [
            _run("node_version", [node, "--version"], source, 10),
            _run("firefox_version", [firefox, "--version"], source, 15, env_extra=ff_env),
            {"name": "firefox_wrapper_head", "returncode": 0, "elapsed_s": 0.0, "stdout_tail": ff_wrapper, "stderr_tail": ""},
            _run("node_check_test", [node, "--check", "tests/test_workbench_eval_inference_ux.cjs"], source, 30),
            _run("node_ux_test", [node, "tests/test_workbench_eval_inference_ux.cjs"], source, 30),
            _run(
                "firefox_experiment_browser",
                [py, "tests/experiment_management_browser.py"],
                source,
                240,
                env_extra=ff_env,
            ),
        ]

        if results[-1]["returncode"] != 0:
            probe_prof = Path(ff_home) / "probe_prof"
            probe_prof.mkdir(parents=True, exist_ok=True)
            results.append(
                _run(
                    "firefox_stderr_probe",
                    [firefox, "--headless", "--no-remote", "--marionette", "--profile", str(probe_prof)],
                    source,
                    6,
                    env_extra=ff_env,
                )
            )

    summary = {
        "ok": all(
            r["returncode"] == 0
            for r in results
            if r["name"] in ("node_check_test", "node_ux_test", "firefox_experiment_browser")
        ),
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
    data = report_text.encode("utf-8")
    if len(data) > 15800:
        report_text = data[-15800:].decode("utf-8", errors="ignore")
    (out_dir / "report.txt").write_text(report_text, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
