"""Real Firefox/MP4 regression for recording, publication, retry and polling.

All API requests go to an isolated fixture server; no GPU jobs or live writes.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlparse

from inference_evaluation_browser import Browser

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'evaluation/scripts')]
from workbench.api import server


def main():
    video_available = False
    requests = []
    video_bytes = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=blue:s=96x64:r=10',
        '-t', '2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
        '-movflags', 'frag_keyframe+empty_moov', '-f', 'mp4', 'pipe:1'])
    folder = 'Output/B1k2026/v0/v00/train009/continuations/append001/step025000/eval/task040/eval001'
    job = dict(id='video-fixture', benchmark='b1k2026', version='V_0_0',
               kind='b1k2026_websocket', state='running', task_id='make_microwave_popcorn',
               folder=folder, record_video=True, native_metrics=[], native_episode_keys=[],
               artifacts=[dict(path='env01/videos/popcorn_301_0.mp4',
                               url='/api/launch/artifact?run=' + folder + '&path=env01/videos/popcorn_301_0.mp4')])
    legacy = dict(_folder='historical-video', version='V_1', task_id=40, status='complete', configuration={},
                  _episodes=[dict(episode_index=1, instance_id=301, success=False, video_file='videos/legacy.mp4')],
                  _videos=['videos/legacy.mp4'], _video_urls={'videos/legacy.mp4': '/api/launch/artifact?run=legacy&path=videos/legacy.mp4'})
    libero = dict(id='libero-video', kind='libero_eval', status='complete',
                  config=dict(version='V_1', suite='libero_spatial', tasks=[0]))

    class Handler(server.Handler):
        root = ROOT / 'evaluation'

        def log_message(self, *args):
            pass

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not u.path.startswith('/api/'):
                return super().do_GET()
            if u.path in ('/api/launch/artifact', '/api/benchmarks/video'):
                requests.append(self.path)
                if not video_available:
                    return self.send_error(404)
                self.send_response(200)
                self.send_header('Content-Type', 'video/mp4')
                self.send_header('Content-Length', str(len(video_bytes)))
                self.end_headers()
                self.wfile.write(video_bytes)
                return
            data = {}
            if u.path == '/api/launch/jobs':
                data = {'jobs': [job] if q.get('benchmark') == ['b1k2026'] else []}
            elif u.path == '/api/benchmarks/jobs':
                data = {'jobs': [libero]}
            elif u.path == '/api/benchmarks/detail':
                data = dict(job=libero, reports=[dict(data=dict(type='libero_eval', suite='libero_spatial',
                            episodes=[dict(task=0, trial=0, initial_state_index=0, success=False, video='libero.mp4')]))])
            elif u.path.endswith('/jobs'):
                data = {'jobs': []}
            elif u.path.endswith('/options'):
                data = dict(tasks=[], gpus=[], versions={}, model_versions={}, checkpoints=[], suites=[], libero={})
            elif u.path == '/api/results':
                data = {'runs': [legacy]}
            elif u.path == '/api/research-graph':
                data = dict(revision=0, items=[], links=[], styles=[])
            self._json(data)

        def do_POST(self):
            self.send_error(405, 'Read-only browser test')

    http = server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    with tempfile.TemporaryDirectory(prefix='evaluation-video-browser-') as profile:
        firefox = subprocess.Popen(['/usr/bin/firefox', '--headless', '--no-remote', '--marionette', '--profile', profile],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    b = Browser()
                    break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError('Firefox did not start')
            b.command('WebDriver:NewSession', {'capabilities': {}})
            b.command('WebDriver:Navigate', {'url': f'http://127.0.0.1:{http.server_port}/?benchmark=b1k2026&page=results'})
            b.wait("return window.workbenchResults?.current()?._raw?.id==='video-fixture'")
            assert '回合结束后自动刷新' in b.js("return $('details').textContent"), 'Waiting must be explained in the visible episode list'

            def refresh():
                b.js("window.workbenchResults.set([window.workbenchBenchmarks.get('b1k2026').results.normalize(" + json.dumps(job) + ")]);renderVideos(window.workbenchResults.current())")

            refresh()
            assert '回合结束后自动刷新' in b.js("return $('video-empty').textContent")
            assert b.js("return $('video-player').hidden")
            assert not requests, 'Do not request an MP4 while its episode is still open'
            job.update(native_metrics=[dict(instance_id=301, success=False, q_score=0, steps=30)],
                       native_episode_keys=['env01/json/popcorn_301_0.json'])
            refresh()
            b.wait("return !$('video-feedback').hidden")
            refresh()
            assert not b.js("return $('video-feedback').hidden"), 'Polling must retain the retry action'
            video_available = True
            b.js("$('video-retry').click()")
            b.wait("return $('video-player').readyState>=2")
            assert b.js("return $('video-feedback').hidden")
            b.js("$('video-player').currentTime=.75")
            b.wait("return !$('video-player').seeking && Math.abs($('video-player').currentTime-.75)<.01")
            request_count = len(requests)
            refresh()
            assert len(requests) == request_count, 'Polling must preserve loaded video'
            assert abs(b.js("return $('video-player').currentTime") - .75) < .01
            job.update(record_video=False, native_metrics=[], native_episode_keys=[], artifacts=[])
            refresh()
            assert b.js("return $('video-empty').textContent") == '本次评估未开启录像'
            assert b.js("return $('video-feedback').hidden")
            for scope, selected_folder, source in [('b1k', 'historical-video', 'run=legacy'),
                                                    ('libero', 'libero/libero-video', 'run=libero-video')]:
                b.js("$('benchmark-choice').value=" + json.dumps(scope) + ";$('benchmark-choice').dispatchEvent(new Event('change'))")
                b.wait("return window.workbenchResults?.current()?._folder===" + json.dumps(selected_folder))
                b.js('chooseEpisode(1)')
                b.wait("return $('video-player').readyState>=2")
                assert source in b.js("return $('video-player').src"), 'Video source must follow the selected benchmark'
                assert b.js("return $('video-feedback').hidden")
            b.js("$('benchmark-choice').value='b1k2026';$('benchmark-choice').dispatchEvent(new Event('change'))")
            b.wait("return window.workbenchResults?.current()?._raw?.id==='video-fixture'")
            refresh()
            assert b.js("return $('video-player').hidden && !$('video-player').getAttribute('src')"), 'Returning to native scope must clear the other recording'
            for width in (1440, 1024, 768, 390, 320):
                b.js(f"const f=document.createElement('iframe');f.id='video-layout';f.style='width:{width}px;height:900px;border:0';f.src='/?benchmark=b1k&page=results';document.body.append(f)")
                b.wait("return !!$('video-layout').contentWindow.workbenchResults?.current()")
                b.js("$('video-layout').contentWindow.chooseEpisode(1)")
                assert b.js("const d=$('video-layout').contentDocument;return d.documentElement.scrollWidth<=d.documentElement.clientWidth+1"), width
                b.js("$('video-layout').remove()")
            print('PASS: recording/publication, retry, real MP4 playback, polling position, disabled recording, three benchmark scopes and five viewport widths')
        finally:
            firefox.terminate()
            firefox.wait(timeout=15)
            http.shutdown()
            http.server_close()
            thread.join(timeout=3)


if __name__ == '__main__':
    main()
