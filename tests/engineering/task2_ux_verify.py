"""Temporary isolated verifier for task 2 (Node check + unit logic + Firefox E2E)."""

from __future__ import annotations

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlparse


LOOPBACK_HOST = "127.0.0.1"
TRAIN003_SHA = "b43523b3af6b47c4548f4b410af2587e68c620c796f93b44536e0daf9f4e12e7"


def _limits_snapshot() -> dict:
    keys = ("RLIMIT_FSIZE", "RLIMIT_CPU", "RLIMIT_AS", "RLIMIT_DATA", "RLIMIT_NOFILE", "RLIMIT_NPROC")
    out = {}
    for k in keys:
        lim = getattr(resource, k, None)
        if lim is not None:
            soft, hard = resource.getrlimit(lim)
            out[k] = [soft, hard]
    return out


def _top_files(root: Path, limit: int = 10, min_bytes: int = 0) -> list[list]:
    rows = []
    if not root.exists():
        return rows
    for p in root.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                sz = p.stat().st_size
                if sz >= min_bytes:
                    rows.append([sz, str(p.relative_to(root))])
        except OSError:
            pass
    rows.sort(reverse=True)
    return rows[:limit]


def _write_minimal_firefox_prefs(profile_dir: Path) -> None:
    prefs = [
        'user_pref("browser.cache.disk.enable", false);',
        'user_pref("browser.cache.disk.capacity", 0);',
        'user_pref("browser.cache.offline.enable", false);',
        'user_pref("browser.cache.memory.enable", true);',
        'user_pref("browser.safebrowsing.enabled", false);',
        'user_pref("browser.safebrowsing.malware.enabled", false);',
        'user_pref("browser.safebrowsing.phishing.enabled", false);',
        'user_pref("browser.safebrowsing.downloads.enabled", false);',
        'user_pref("toolkit.telemetry.enabled", false);',
        'user_pref("toolkit.telemetry.unified", false);',
        'user_pref("toolkit.telemetry.archive.enabled", false);',
        'user_pref("datareporting.healthreport.uploadEnabled", false);',
        'user_pref("datareporting.policy.dataSubmissionEnabled", false);',
        'user_pref("app.normandy.enabled", false);',
        'user_pref("app.shield.optoutstudies.enabled", false);',
        'user_pref("services.settings.server", "");',
        'user_pref("dom.storage.default_quota", 1024);',
        'user_pref("dom.indexedDB.enabled", false);',
        'user_pref("browser.places.speculativeConnect.enabled", false);',
        'user_pref("places.history.enabled", false);',
        'user_pref("browser.formfill.enable", false);',
        'user_pref("browser.sessionstore.interval", 3600000);',
        'user_pref("browser.sessionstore.max_tabs_undo", 0);',
        'user_pref("browser.sessionstore.resume_from_crash", false);',
        'user_pref("browser.shell.checkDefaultBrowser", false);',
        'user_pref("browser.startup.homepage_override.mstone", "ignore");',
        'user_pref("browser.newtabpage.enabled", false);',
        'user_pref("browser.translations.enable", false);',
        'user_pref("browser.urlbar.quicksuggest.enabled", false);',
        'user_pref("browser.discovery.enabled", false);',
        'user_pref("browser.region.network.url", "");',
        'user_pref("extensions.autoDisableScopes", 15);',
        'user_pref("extensions.systemAddon.update.enabled", false);',
        'user_pref("extensions.update.enabled", false);',
        'user_pref("media.gmp-manager.url", "");',
        'user_pref("security.remote_settings.crlite_filters.enabled", false);',
        'user_pref("network.dns.disablePrefetch", true);',
        'user_pref("network.prefetch-next", false);',
        'user_pref("network.http.speculative-parallel-limit", 0);',
        'user_pref("network.captive-portal-service.enabled", false);',
        'user_pref("network.connectivity-service.enabled", false);',
        'user_pref("startup.homepage_welcome_url", "about:blank");',
        'user_pref("browser.startup.page", 0);',
        'user_pref("browser.tabs.crashReporting.sendReport", false);',
        'user_pref("toolkit.crashreporter.enabled", false);',
        'user_pref("nglayout.debug.disable_xul_cache", true);',
        'user_pref("nglayout.debug.disable_xul_fastload", true);',
    ]
    (profile_dir / "user.js").write_text("\n".join(prefs) + "\n", encoding="utf-8")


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


def _ignore_sigxfsz() -> None:
    # Keep the kernel's 8 MiB RLIMIT_FSIZE intact while converting the fatal
    # SIGXFSZ on Firefox 152's optional startupCache/scriptCache-new.bin into
    # a non-fatal EFBIG write error.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)


def _run_task2_firefox_e2e(source: Path, firefox: str, ff_env: dict[str, str], ff_home: Path) -> dict:
    start = time.monotonic()
    sys.path.insert(0, str(source / "tests"))
    from inference_evaluation_browser import Browser

    ui_dir = source / "workbench/ui"
    run_id = "b1k2026__v0__v04__train003"
    cp_path = "/fixture/Output/B1k2026/v0/v04/train003/step020000/checkpoint"
    train_job = dict(
        run=run_id,
        benchmark="b1k2026",
        version="V_0_4",
        arm="baseline",
        state="complete",
        formal_training_number=3,
        step=20000,
        max_steps=20000,
        can_delete_checkpoint=True,
        task=40,
        gpus=[2],
        notes="auto-0000111122223333 | V0.4 示教底盘任务裕度对照",
    )
    checkpoints = [dict(step=20000, path=cp_path, sha=TRAIN003_SHA, checkpoint_sha256=TRAIN003_SHA)]
    eval008_log = "\n".join([
        "[env01/evaluator.log; exit=None]",
        "",
        "Traceback (most recent call last):",
        '  File "/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/runner.py", line 487, in <module>',
        "    raise SystemExit(main())",
        '  File "/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/runner.py", line 304, in main',
        "    from .full_scene_protocol import validate_paired_instance_seeds",
        "\x1b[31mImportError: attempted relative import with no known parent package\x1b[0m",
    ])
    ti = {
        "run_id": run_id,
        "optimizer_step": 20000,
        "complete": True,
        "checkpoint_sha256": TRAIN003_SHA,
    }
    native_jobs = [
        dict(
            id="c247732528c6",
            version="V_0_4",
            kind="b1k2026_websocket",
            folder="Output/B1k2026/v0/v04/train003/step020000/eval/task040/eval007",
            physical_evaluation_name="eval007",
            display_evaluation_name="Eval001",
            evaluation_number=1,
            evaluation_purpose="抓袋",
            evaluation_category="complete",
            evaluation_budget_steps=2000,
            evaluation_capture="20261201-001920-c8eb0e81",
            evaluation_stage_ids=["task040_1967bff4ce71"],
            task_id="make_microwave_popcorn",
            state="complete",
            valid_episodes=10,
            planned_episodes=10,
            checkpoint_sha256=TRAIN003_SHA,
            management={"delete": True},
            notes="auto-13c7b75f8a0a38c07b601fa89b737fcc",
            log_tail="AttributeError: 'omni.ui._ui.AbstractItem' object has no attribute 'path'",
            policy_identity={"checkpoint": cp_path, "checkpoint_sha256": TRAIN003_SHA, "training_identity": ti},
            native_metrics=[{"valid": True, "success": i == 0} for i in range(10)],
        ),
        dict(
            id="c9b8a385e076",
            version="V_0_4",
            kind="b1k2026_websocket",
            folder="Output/B1k2026/v0/v04/train003/step020000/eval/task040/eval008",
            physical_evaluation_name="eval008",
            display_evaluation_name="工程记录 c9b8a385",
            evaluation_purpose="完整任务评估",
            evaluation_category="no_valid_result",
            task_id="make_microwave_popcorn",
            state="failed",
            valid_episodes=0,
            planned_episodes=10,
            checkpoint_sha256=TRAIN003_SHA,
            management={"delete": True},
            notes="auto-b991fa154a8e45aea6b4a585070d59db | <img src=x onerror=window.__xss=1>",
            log_tail=eval008_log,
            policy_identity={"checkpoint": cp_path, "checkpoint_sha256": TRAIN003_SHA, "training_identity": ti},
            native_metrics=[],
        ),
        dict(
            id="eval-null-001",
            version="V_0_4",
            kind="b1k2026_websocket",
            folder="Output/B1k2026/v0/v04/train003/step020000/eval/task040/eval009",
            physical_evaluation_name="eval009",
            display_evaluation_name="工程记录 null01",
            evaluation_purpose="完整任务评估",
            evaluation_category="no_valid_result",
            task_id="make_microwave_popcorn",
            state="failed",
            valid_episodes=None,
            planned_episodes=10,
            checkpoint_sha256=TRAIN003_SHA,
            management={"delete": True},
            notes="手动备注测试",
            failure_reason="ValueError: bad protocol config",
            policy_identity={"checkpoint": cp_path, "checkpoint_sha256": TRAIN003_SHA, "training_identity": ti},
            native_metrics=[],
        ),
    ]
    inference_jobs = [
        dict(id="1995902:1599181401", pid=1995902, start_ticks=1599181401, active=True, state="ready", lifecycle="temporary"),
        dict(id="1313998:1597393749", pid=1313998, start_ticks=1597393749, active=False, state="stopped", lifecycle="temporary"),
        dict(id="2000001:100", pid=2000001, start_ticks=100, active=False, state="stopped", lifecycle="persistent"),
    ]

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ui_dir), **kwargs)

        def log_message(self, *args):
            pass

        def reply(self, data, status=200):
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not u.path.startswith("/api/"):
                if u.path in ("/", "/workbench"):
                    html_body = (ui_dir / "unified_workbench.html").read_text(encoding="utf-8")
                    probe = "<script>window.__uxPageErrors=[];window.addEventListener('error',e=>window.__uxPageErrors.push(String(e.message||e)));</script>"
                    html_body = html_body.replace("<head>", "<head>" + probe, 1)
                    data = html_body.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                return super().do_GET()
            if u.path == "/api/training/jobs":
                if q.get("device") == ["a100"] and q.get("benchmark") == ["b1k2026"]:
                    return self.reply({"jobs": [train_job]})
                return self.reply({"jobs": []})
            if u.path == "/api/training/detail":
                return self.reply({"job": train_job, "checkpoints": checkpoints, "configuration": {"tasks": [40], "optimizer_steps": 20000}})
            if u.path == "/api/launch/jobs":
                return self.reply({"jobs": native_jobs if q.get("benchmark") == ["b1k2026"] else []})
            if u.path == "/api/inference/jobs":
                return self.reply({"jobs": inference_jobs})
            if u.path == "/api/services":
                return self.reply({"local": {"ok": True, "gpus": []}, "remote": {"ok": True, "gpus": []}})
            if u.path == "/api/launch/pipeline":
                return self.reply({"jobs": []})
            if u.path == "/api/results":
                return self.reply({"runs": []})
            if u.path == "/api/benchmarks/jobs":
                return self.reply({"jobs": []})
            if u.path == "/api/agent-experiments":
                return self.reply({"experiments": []})
            if u.path == "/api/engineering-catalog":
                return self.reply({"jobs": []})
            if u.path == "/api/research-graph":
                return self.reply({"revision": 0, "items": [], "links": [], "styles": []})
            if u.path == "/api/checkpoint-notes":
                return self.reply({"notes": {}, "devices": {}})
            return self.reply({})

    http = ThreadingHTTPServer((LOOPBACK_HOST, 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    srv_host, srv_port = http.server_address
    base = f"http://{srv_host}:{srv_port}/workbench?benchmark=b1k2026&view=legacy"
    proc = None
    last_diag = ""
    prof_path = None
    try:
        with tempfile.TemporaryDirectory(prefix="task2-ff-profile-", dir=str(ff_home)) as profile:
            prof_path = Path(profile)
            _write_minimal_firefox_prefs(prof_path)
            proc = subprocess.Popen(
                [firefox, "--headless", "--no-remote", "--marionette", "--profile", profile],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ, **ff_env},
                preexec_fn=_ignore_sigxfsz,
            )
            b = None
            for _ in range(120):
                try:
                    b = Browser()
                    break
                except OSError:
                    time.sleep(0.1)
            if b is None:
                out, err = proc.communicate(timeout=3) if proc.poll() is not None else ("", "timeout waiting for marionette")
                raise RuntimeError(f"Firefox marionette did not start: rc={proc.returncode} stdout={out[-500:]} stderr={err[-1000:]}")
            b.command("WebDriver:NewSession", {"capabilities": {"alwaysMatch": {"acceptInsecureCerts": True}}})
            b.command("WebDriver:Navigate", {"url": base})
            b.wait("return !document.getElementById('refresh').disabled && document.getElementById('source-state').textContent.includes('已同步')")

            def pick(kind: str, label_substr: str):
                code = (
                    f"[...document.querySelectorAll('#tree [data-kind={kind}]')].find(x=>"
                    f"(x.querySelector('.tree-name')?.textContent||x.querySelector('.tree-evaluation-name')?.textContent||'').includes({json.dumps(label_substr)}))"
                )
                for _ in range(10):
                    if b.js("return !!" + code):
                        break
                    b.js(
                        "document.querySelectorAll('#tree .tree-row').forEach(row=>{"
                        "const node=row.querySelector('[data-kind]'),toggle=row.querySelector('[data-expand]');"
                        "if(node&&['research','family','version','train','checkpoint','task','group'].includes(node.dataset.kind)&&toggle&&toggle.getAttribute('aria-expanded')==='false')toggle.click();"
                        "});return true"
                    )
                    time.sleep(0.12)
                b.wait("return !!" + code)
                b.js(code + ".click();return true")

            checks = []
            # 1. Training overview: null-valid no_valid_result row folded into details.ov-fold
            pick("train", "Train003")
            last_diag = json.dumps(b.js("""
                const ov=document.getElementById('train-overview');
                return {
                    hidden: ov?ov.hidden:null,
                    ovText: ov?ov.textContent.slice(0,400):null,
                    foldSummaries: ov?[...ov.querySelectorAll('details summary')].map(s=>s.textContent):[],
                    cacheSize: window.workbenchUxEnhancer?window.workbenchUxEnhancer.evalMetaById.size:null,
                    errors: window.__uxPageErrors||[],
                };
            """), ensure_ascii=False)
            b.wait("return !document.getElementById('train-overview').hidden && !!document.querySelector('#train-overview details.ov-fold')")
            ov_check = b.js("""
                const ov=document.getElementById('train-overview');
                const fold=ov.querySelector('details.ov-fold');
                const h3=[...ov.querySelectorAll('h3')].find(h=>h.textContent.trim().startsWith('已产生结果'));
                const next=h3?h3.nextElementSibling:null;
                return {
                    foldOpen: fold.open,
                    summary: fold.querySelector('summary').textContent,
                    foldRows: fold.querySelectorAll('tbody tr').length,
                    primaryHasNull: next && next.classList.contains('ov-scroll') ? next.textContent.includes('null01') : false,
                    primaryHasEval001: next && next.classList.contains('ov-scroll') ? next.textContent.includes('Eval001') : false,
                };
            """)
            assert ov_check["foldOpen"] is False, ov_check
            assert ov_check["summary"] == "工程记录 / 无有效结果（2组）", ov_check
            assert ov_check["foldRows"] == 2, ov_check
            assert ov_check["primaryHasNull"] is False, ov_check
            assert ov_check["primaryHasEval001"] is True, ov_check
            tr_note = b.js("return document.querySelector('#inspector .wb-human-note')?.textContent")
            tr_trace = b.js("return document.querySelector('#inspector details.wb-trace-fold code')?.textContent")
            assert tr_note == "V0.4 示教底盘任务裕度对照", tr_note
            assert tr_trace == "auto-0000111122223333", tr_trace
            checks.append("overview_fold_and_train_note_separation")

            # 2. Folder list: no_valid_result evaluations folded inside details.ux-eval-fold
            pick("group", "工程 / 无效尝试")
            b.wait("return !!document.querySelector('#content .folder-list details.ux-eval-fold')")
            fl_check = b.js("""
                const fl=document.querySelector('#content .folder-list');
                const fold=fl.querySelector('details.ux-eval-fold');
                const topEntries=[...fl.children].filter(el=>el.classList.contains('folder-entry')).length;
                return {
                    open: fold.open,
                    summary: fold.querySelector('summary').textContent,
                    topEntries,
                    foldedEntries: fold.querySelectorAll('.folder-entry').length,
                };
            """)
            assert fl_check["open"] is False, fl_check
            assert fl_check["summary"] == "无有效结果 / 失败评估（2 项）", fl_check
            assert fl_check["topEntries"] == 0, fl_check
            assert fl_check["foldedEntries"] == 2, fl_check
            b.js("document.querySelector('#content details.ux-eval-fold > summary').click();return true")
            b.wait("return document.querySelector('#content details.ux-eval-fold').open===true")
            b.js("[...document.querySelectorAll('#content details.ux-eval-fold .folder-entry')].find(x=>x.textContent.includes('c9b8a385')).click();return true")
            b.wait("return !!document.querySelector('#inspector dd.wb-failure-summary')")

            # 3. Inspector: failure summary, XSS safety, note separation & idempotency
            eval8 = b.js("""
                window.workbenchUxEnhancer.enhanceAll();
                window.workbenchUxEnhancer.enhanceAll();
                const insp=document.getElementById('inspector');
                return {
                    summaries: [...insp.querySelectorAll('dd.wb-failure-summary')].map(x=>x.textContent),
                    humanNote: insp.querySelector('.wb-human-note')?.textContent,
                    traceOpen: insp.querySelector('details.wb-trace-fold')?.open,
                    traceCode: insp.querySelector('details.wb-trace-fold code')?.textContent,
                    imgCount: insp.querySelectorAll('dd img').length,
                    xss: window.__xss || null,
                };
            """)
            assert eval8["summaries"] == ["ImportError: attempted relative import with no known parent package"], eval8
            assert eval8["humanNote"] == "<img src=x onerror=window.__xss=1>", eval8
            assert eval8["traceOpen"] is False, eval8
            assert eval8["traceCode"] == "auto-b991fa154a8e45aea6b4a585070d59db", eval8
            assert eval8["imgCount"] == 0 and eval8["xss"] is None, eval8

            pick("eval", "null01")
            b.wait("return document.querySelector('#inspector dd.wb-failure-summary')?.textContent==='ValueError: bad protocol config'")
            eval9 = b.js("""
                const insp=document.getElementById('inspector');
                return {
                    traceCount: insp.querySelectorAll('details.wb-trace-fold').length,
                    text: insp.textContent,
                };
            """)
            assert eval9["traceCount"] == 0 and "手动备注测试" in eval9["text"], eval9

            pick("eval", "Eval001")
            b.wait("return document.querySelector('#inspector details.wb-trace-fold code')?.textContent==='auto-13c7b75f8a0a38c07b601fa89b737fcc'")
            eval7 = b.js("""
                const insp=document.getElementById('inspector');
                return {
                    summaryCount: insp.querySelectorAll('dd.wb-failure-summary').length,
                    humanNote: insp.querySelector('.wb-human-note')?.textContent,
                };
            """)
            assert eval7["summaryCount"] == 0, eval7
            assert eval7["humanNote"] == "无人工备注", eval7
            checks.append("folder_fold_failure_summary_note_split_xss_and_idempotency")

            # 4. Inference list: fetch interception + folding stopped temporary records while keeping fold state
            b.js("""
                window.__infDone = null;
                fetch('/api/inference/jobs?benchmark=b1k2026&device=a100').then(()=>new Promise(resolve=>{
                    const box=document.getElementById('wb-inference-jobs')||(()=>{const d=document.createElement('div');d.id='wb-inference-jobs';document.body.appendChild(d);return d;})();
                    box.innerHTML='';
                    const keep1=document.createElement('div');keep1.dataset.state='ready';keep1.dataset.lifecycle='temporary';keep1.dataset.active='true';keep1.textContent='active-temp';
                    const keep2=document.createElement('div');keep2.dataset.state='stopped';keep2.dataset.lifecycle='persistent';keep2.dataset.active='false';keep2.textContent='stopped-persist';
                    const fold1=document.createElement('a');fold1.href='/?lineage_target='+encodeURIComponent(JSON.stringify({type:'launch-service',pid:1313998,start_ticks:1597393749}));fold1.textContent='stopped-temp-cached';
                    const fold2=document.createElement('div');fold2.dataset.state='stopped';fold2.dataset.lifecycle='temporary';fold2.dataset.active='false';fold2.textContent='stopped-temp-attr';
                    box.appendChild(keep1);box.appendChild(keep2);box.appendChild(fold1);box.appendChild(fold2);
                    setTimeout(()=>{
                        const fold=box.querySelector('details.wb-inference-fold');
                        const initial={
                            hasFold:!!fold,
                            open:fold?fold.open:null,
                            summary:fold?fold.querySelector('summary').textContent:null,
                            topTexts:[...box.children].filter(el=>el.tagName!=='DETAILS').map(el=>el.textContent),
                            foldedTexts:fold?[...fold.children].filter(el=>el.tagName!=='SUMMARY').map(el=>el.textContent):[],
                        };
                        if(fold){fold.querySelector('summary').click();}
                        window.workbenchUxEnhancer.enhanceAll();
                        window.__infDone={
                            initial,
                            persistedOpen:fold?fold.open:null,
                            errors:window.__uxPageErrors||[],
                        };
                        resolve();
                    },200);
                })).catch(e=>{window.__infDone={error:String(e)};});
                return true;
            """)
            b.wait("return !!window.__infDone")
            inf_check = b.js("return window.__infDone")
            assert "error" not in inf_check, inf_check
            assert inf_check["initial"]["hasFold"] is True, inf_check
            assert inf_check["initial"]["open"] is False, inf_check
            assert inf_check["initial"]["summary"] == "已停止的临时推理记录（2 条）", inf_check
            assert set(inf_check["initial"]["topTexts"]) == {"active-temp", "stopped-persist"}, inf_check
            assert set(inf_check["initial"]["foldedTexts"]) == {"stopped-temp-cached", "stopped-temp-attr"}, inf_check
            assert inf_check["persistedOpen"] is True, inf_check
            assert inf_check["errors"] == [], inf_check
            checks.append("inference_fold_fetch_intercept_and_zero_page_errors")

            top_files = _top_files(prof_path, limit=5)
            return {
                "name": "task2_firefox_e2e",
                "cmd": ["firefox_e2e_task2_4_behaviors"],
                "returncode": 0,
                "elapsed_s": round(time.monotonic() - start, 2),
                "stdout_tail": "PASS: " + ", ".join(checks) + "\nprofile_top=" + json.dumps(top_files),
                "stderr_tail": "",
            }
    except Exception:
        import traceback
        poll = proc.poll() if proc is not None else None
        extra_err = f"\n[diag] {last_diag}"
        extra_err += f"\n[ff_home_top] {json.dumps(_top_files(ff_home, limit=10))}"
        if proc is not None and poll is not None:
            try:
                _, se = proc.communicate(timeout=2)
                extra_err += f"\n[firefox rc={poll}] {se[-800:]}"
            except Exception:
                pass
        return {
            "name": "task2_firefox_e2e",
            "cmd": ["firefox_e2e_task2_4_behaviors"],
            "returncode": 1,
            "elapsed_s": round(time.monotonic() - start, 2),
            "stdout_tail": "",
            "stderr_tail": (traceback.format_exc() + extra_err)[-4000:],
        }
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        http.shutdown()


def main() -> int:
    source = Path("/source").resolve()
    out_dir = Path(os.environ["MEMORY_VLA_RESULT_DIR"])
    node = shutil.which("node") or "/usr/bin/node"
    py = shutil.which("python3") or sys.executable
    firefox = shutil.which("firefox") or "/usr/bin/firefox"

    with tempfile.TemporaryDirectory(prefix="ff-home-") as ff_home:
        ff_home_path = Path(ff_home)
        shim_dir = ff_home_path / "bin"
        _make_which_shim(shim_dir)
        cache_dir = ff_home_path / "cache"
        config_dir = ff_home_path / "config"
        cache_dir.mkdir(exist_ok=True)
        config_dir.mkdir(exist_ok=True)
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

        results = [
            {"name": "sandbox_limits", "returncode": 0, "elapsed_s": 0.0, "stdout_tail": json.dumps(_limits_snapshot()), "stderr_tail": ""},
            _run("node_version", [node, "--version"], source, 10),
            _run("firefox_version", [firefox, "--version"], source, 15, env_extra=ff_env),
            _run("node_check_test", [node, "--check", "tests/test_workbench_eval_inference_ux.cjs"], source, 30),
            _run("node_ux_test", [node, "tests/test_workbench_eval_inference_ux.cjs"], source, 30),
            _run(
                "firefox_experiment_browser",
                [py, "tests/experiment_management_browser.py"],
                source,
                120,
                env_extra=ff_env,
            ),
            _run_task2_firefox_e2e(source, firefox, ff_env, ff_home_path),
        ]

    summary = {
        "ok": all(
            r["returncode"] == 0
            for r in results
            if r["name"] in ("node_check_test", "node_ux_test", "task2_firefox_e2e")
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
