"""Run the required isolated browser commands serially (Firefox shares port 2828)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'evaluation/scripts')]
from workbench.api import server


class Fixture(server.Handler):
    root = ROOT / 'evaluation'

    def log_message(self, *args):
        pass

    def do_GET(self):
        route = self.path.split('?')[0]
        if route == '/__acceptance__':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(b'<!doctype html><html><body style="margin:0"></body></html>')
            return
        if not route.startswith('/api/'):
            return super().do_GET()
        data = {}
        if route.endswith('/jobs'):
            data = {'jobs': []}
        elif route == '/api/results':
            data = {'runs': []}
        elif route == '/api/services':
            data = {k: dict(ok=True, gpus=[], processes=[]) for k in ('local', 'remote', 'a6000')}
        elif route.endswith('/options'):
            data = dict(ready=True, tasks=[dict(id=21,name='collecting_childrens_toys'),dict(id=40,name='make_microwave_popcorn')], gpus=[dict(index=0,total_mb=48000,used_mb=0)], model_versions={}, suites=[], libero={})
        elif route == '/api/checkpoint-notes':
            data = dict(notes={}, devices={})
        self._json(data)

    def do_POST(self):
        self._json({'error': 'Bootstrap fixture rejects every write'}, 405)


def main():
    output = Path(os.environ.get('ACCEPTANCE_OUTPUT', '/tmp/memory-vla-ui-acceptance'))
    output.mkdir(parents=True, exist_ok=True)
    http = server.ThreadingHTTPServer(('127.0.0.1', 0), Fixture)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    commands = [
        ['python3', 'tests/experiment_management_browser.py'],
        ['python3', 'tests/workbench_shared_browser.py'],
        ['python3', 'tests/workbench_presentation_browser.py'],
        ['python3', 'tests/inference_evaluation_browser.py', f'http://127.0.0.1:{http.server_port}'],
        ['python3', 'tests/inference_source_sync_browser.py'],
        ['python3', 'tests/evaluation_startup_feedback_browser.py'],
        ['python3', 'tests/n17_training_browser.py'],
        ['node', 'tests/workbench_layout_browser.cjs'],
        ['node', 'tests/unified_workbench_browser.cjs'],
    ]
    if len(sys.argv) > 1:
        commands = [c for c in commands if any(name in c[1] for name in sys.argv[1:])]
    results = []
    for command in commands:
        name = Path(command[1]).stem
        started = time.monotonic()
        print('RUN:', ' '.join(command), flush=True)
        env = dict(os.environ, PYTHONPATH='.:evaluation/scripts:train', PYTHONUNBUFFERED='1',
                   SCREENSHOT_DIR=str(output / 'layout'))
        with (output / (name + '.log')).open('w') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                code = process.wait(timeout=300)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=20)
                code = 124
        result = dict(command=command, exit_code=code, seconds=round(time.monotonic()-started, 2))
        results.append(result)
        (output / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if code:
            print((output / (name + '.log')).read_text()[-5000:], flush=True)
    http.shutdown()
    return int(any(r['exit_code'] for r in results))


if __name__ == '__main__':
    sys.exit(main())
