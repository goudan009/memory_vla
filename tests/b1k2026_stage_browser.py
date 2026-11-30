"""Real Task40 catalog + production selector/scope in isolated Firefox.

Only a fixture HTTP server is used; writes are rejected. No live service reload,
GPU, training or evaluation submission. Full-page regression is separate.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlparse

from inference_evaluation_browser import Browser
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.b1k2026.stages.catalog import registry_options, sampling_preview


def main():
    writes, previews = [], []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == '/':
                body = b'''<!doctype html><meta charset="utf-8">
                <link rel="stylesheet" href="/stage_selector.css">
                <div id="scope"></div><script src="/stage_selector.js"></script>
                <script src="/stage_scope.js"></script><script>
                window.changes=0;
                window.scope=workbenchStageScope.create(document.getElementById('scope'),
                    'train',()=>{changes++});
                window.stride=1;
                scope.setScope({task:40,device:'local',stride:()=>stride});
                </script>'''
                mime = 'text/html'
            elif u.path in ('/stage_selector.css', '/stage_selector.js', '/stage_scope.js'):
                body = (ROOT/'workbench/ui'/u.path[1:]).read_bytes()
                mime = 'text/css' if u.path.endswith('.css') else 'text/javascript'
            elif u.path == '/api/b1k2026/stages/options':
                device = q['device'][0]
                # Deliberately late obsolete response for scope-race regression.
                if device == 'a100':
                    time.sleep(.2)
                body = json.dumps(registry_options(ROOT, int(q['task'][0]), device)).encode()
                mime = 'application/json'
            elif u.path == '/api/b1k2026/stages/preview':
                previews.append(q)
                body = json.dumps(sampling_preview(ROOT, int(q['task'][0]), q['device'][0],
                    q['stage'], q['sha'][0], int(q['stride'][0]))).encode()
                mime = 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass  # A disposed iframe cancels its pending catalog request.
        def do_POST(self):
            writes.append(self.path)
            self.send_error(403)
    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    http.daemon_threads = True
    threading.Thread(target=http.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(prefix='stage-browser-') as profile:
        process = subprocess.Popen(['/usr/bin/firefox', '--headless', '--no-remote',
            '--marionette', '--profile', profile], stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        browser = None
        try:
            for _ in range(100):
                try:
                    browser = Browser()
                    break
                except OSError:
                    time.sleep(.1)
            if browser is None:
                raise RuntimeError('Firefox did not start')
            browser.command('WebDriver:NewSession', {'capabilities': {}})
            browser.command('WebDriver:Navigate', {'url': f'http://127.0.0.1:{http.server_port}/'})
            browser.wait("return document.querySelectorAll('input[type=checkbox]').length===8")
            browser.wait("return document.body.textContent.includes('只读预览')")
            assert browser.js('return scope.request()') is None
            browser.js("document.querySelector('input[type=checkbox]').click(); return true")
            assert browser.js("try{scope.request();return false}catch(e){return e.message.includes('尚未验收')}")
            assert browser.js('return changes') >= 2
            browser.js("document.querySelector('button').click();return true")
            assert browser.js('return scope.request()') is None
            browser.js('stride=4;scope.preview();return true')
            browser.wait("return document.body.textContent.includes('只读预览')")
            browser.js("scope.setScope({task:40,device:'a100'});scope.dispose();return true")
            time.sleep(.4)
            assert browser.js("return document.getElementById('scope').hidden")
            browser.js("scope.setScope({task:40,device:'local',stride:()=>stride});return true")
            browser.wait("return document.querySelectorAll('input[type=checkbox]').length===8")
            assert browser.js('return scope.request()') is None
            for width in (1440, 1024, 768, 390, 320):
                # iframe gives exact CSS viewport, independent of Firefox's
                # minimum top-level window width.
                browser.js(f"""document.querySelector('iframe')?.remove();
                    const frame=document.createElement('iframe');frame.style.width='{width}px';
                    frame.style.height='2200px';frame.style.border='0';frame.src='/';
                    document.body.append(frame);return true""")
                browser.wait("return document.querySelector('iframe').contentDocument.querySelectorAll('input[type=checkbox]').length===8")
                bounds = browser.js("""const d=document.querySelector('iframe').contentDocument;
                    return {width:d.documentElement.clientWidth,scroll:d.documentElement.scrollWidth}""")
                assert bounds['width'] == width, bounds
                assert bounds['scroll'] <= width+1, bounds
            assert not writes, writes
            assert any(q['stride'] == ['4'] for q in previews)
            print('PASS: real 8-stage catalog, native full bypass, blocked partial, preview, '
                  'device/race isolation, five CSS widths; no writes or GPU jobs')
        finally:
            if browser is not None:
                browser.socket.close()
            process.terminate()
            process.wait(timeout=20)
            http.shutdown()


if __name__ == '__main__':
    main()
