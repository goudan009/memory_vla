"""Temporary diagnostic probe: find exact SIGXFSZ file/fd and read native eval attachment lines."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time


def _make_which_shim(bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "which"
    shim.write_text(
        "#!/bin/sh\n"
        "target=\"$1\"\n"
        "case \"$target\" in\n"
        "  */*)\n"
        "    if [ -x \"$target\" ] && [ ! -d \"$target\" ]; then\n"
        "      printf '%s\\n' \"$target\"\n"
        "      exit 0\n"
        "    fi\n"
        "    exit 1\n"
        "    ;;\n"
        "esac\n"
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


def _write_prefs(profile_dir: Path) -> None:
    prefs = [
        'user_pref("browser.cache.disk.enable", false);',
        'user_pref("browser.cache.disk.capacity", 0);',
        'user_pref("browser.cache.offline.enable", false);',
        'user_pref("browser.safebrowsing.enabled", false);',
        'user_pref("toolkit.telemetry.enabled", false);',
        'user_pref("datareporting.healthreport.uploadEnabled", false);',
        'user_pref("services.settings.server", "");',
        'user_pref("dom.indexedDB.enabled", false);',
        'user_pref("places.history.enabled", false);',
        'user_pref("browser.sessionstore.resume_from_crash", false);',
        'user_pref("extensions.autoDisableScopes", 15);',
        'user_pref("media.gmp-manager.url", "");',
        'user_pref("security.remote_settings.crlite_filters.enabled", false);',
        'user_pref("nglayout.debug.disable_xul_cache", true);',
        'user_pref("nglayout.debug.disable_xul_fastload", true);',
    ]
    (profile_dir / "user.js").write_text("\n".join(prefs) + "\n", encoding="utf-8")


def _probe_sigxfsz(firefox: str, ff_env: dict[str, str], ff_home: Path) -> dict:
    prof = ff_home / "sig_prof"
    prof.mkdir(parents=True, exist_ok=True)
    _write_prefs(prof)
    cmd = [
        "strace", "-f", "-y", "-s", "160",
        "-e", "trace=openat,ftruncate,truncate,fallocate,pwrite64,write",
        "-e", "signal=SIGXFSZ",
        firefox, "--headless", "--no-remote", "--marionette", "--profile", str(prof),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env={**os.environ, **ff_env},
    )
    tail = deque(maxlen=80)
    big_ops = []
    hits = []
    deadline = time.monotonic() + 12.0
    assert proc.stderr is not None
    try:
        while time.monotonic() < deadline:
            line = proc.stderr.readline()
            if not line:
                if proc.poll() is not None:
                    break
                continue
            s = line.rstrip("\n")
            if "SIGXFSZ" in s or "EFBIG" in s:
                hits.append(s)
            if any(k in s for k in ("ftruncate(", "truncate(", "fallocate(")):
                big_ops.append(s)
                if len(big_ops) > 40:
                    big_ops.pop(0)
            tail.append(s)
            if "+++ killed by SIGXFSZ +++" in s or len(hits) >= 10:
                break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)

    # Also test running Firefox with python preexec ignoring SIGXFSZ? Wait: check first what triggered it.
    top_all = []
    for p in ff_home.rglob("*"):
        try:
            if p.is_file():
                top_all.append([p.stat().st_size, str(p.relative_to(ff_home))])
        except OSError:
            pass
    top_all.sort(reverse=True)
    return {
        "rc": proc.returncode,
        "sigxfsz_hits": hits,
        "ftruncate_fallocate": big_ops,
        "tail": list(tail)[-30:],
        "top_files": top_all[:15],
    }


def _probe_sig_ign(firefox: str, ff_env: dict[str, str], ff_home: Path) -> dict:
    """Quickly test if ignoring SIGXFSZ reveals EFBIG or lets Firefox stay alive past 8s."""
    import signal
    prof = ff_home / "ign_prof"
    prof.mkdir(parents=True, exist_ok=True)
    _write_prefs(prof)
    proc = subprocess.Popen(
        [firefox, "--headless", "--no-remote", "--marionette", "--profile", str(prof)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, **ff_env},
        preexec_fn=lambda: signal.signal(signal.SIGXFSZ, signal.SIG_IGN),
    )
    time.sleep(7.0)
    alive = proc.poll() is None
    rc = proc.poll()
    proc.terminate()
    try:
        out, err = proc.communicate(timeout=4)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate(timeout=4)
    return {"alive_at_7s": alive, "rc_at_7s": rc, "out": out[-800:], "err": err[-800:]}


def main() -> int:
    source = Path("/source").resolve()
    out_dir = Path(os.environ["MEMORY_VLA_RESULT_DIR"])
    firefox = shutil.which("firefox") or "/usr/bin/firefox"

    uw_lines = (source / "workbench/ui/unified_workbench.js").read_text(encoding="utf-8").splitlines()
    uw_slice = "\n".join(f"{i}: {uw_lines[i - 1]}" for i in range(155, min(206, len(uw_lines) + 1)))

    with tempfile.TemporaryDirectory(prefix="ff-diag-") as ff_home:
        ff_home_path = Path(ff_home)
        shim_dir = ff_home_path / "bin"
        _make_which_shim(shim_dir)
        cache_dir = ff_home_path / "cache"
        config_dir = ff_home_path / "config"
        cache_dir.mkdir()
        config_dir.mkdir()
        ff_env = {
            "HOME": ff_home,
            "XDG_RUNTIME_DIR": ff_home,
            "XDG_CACHE_HOME": str(cache_dir),
            "XDG_CONFIG_HOME": str(config_dir),
            "TMPDIR": ff_home,
            "MOZ_HEADLESS": "1",
            "MOZ_DISABLE_CONTENT_SANDBOX": "1",
            "MOZ_CRASHREPORTER_DISABLE": "1",
            "PATH": f"{shim_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        }
        sig_probe = _probe_sigxfsz(firefox, ff_env, ff_home_path)
        ign_probe = _probe_sig_ign(firefox, ff_env, ff_home_path)

    report = json.dumps({"sig_probe": sig_probe, "ign_probe": ign_probe}, ensure_ascii=False, indent=2)
    text = report + "\n\n=== unified_workbench.js 155-205 ===\n" + uw_slice
    data = text.encode("utf-8")
    if len(data) > 15800:
        text = data[-15800:].decode("utf-8", errors="ignore")
    (out_dir / "report.txt").write_text(text, encoding="utf-8")
    print(json.dumps({"sig_hits": len(sig_probe["sigxfsz_hits"]), "alive_at_7s": ign_probe["alive_at_7s"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
