"""CPU-only actual result inspector + local synthetic HTTP/video, no lab services.
PYTHONPATH=.:tests PAPER_TEST_CHROMIUM=/path/to/chromium python tests/result_stability_browser.py
"""
import json
import os
from http.server import ThreadingHTTPServer
from pathlib import Path
import subprocess
import tempfile
import threading
from urllib.parse import parse_qs, urlencode, urlsplit

from playwright.sync_api import sync_playwright
from ui_acceptance_browser import AcceptanceFixture, JOBS


class Viewer(AcceptanceFixture):
    selected_reads = []
    video = b''

    def do_GET(self):
        url = urlsplit(self.path)
        q = parse_qs(url.query)
        if url.path == '/api/launch/artifact':
            self.send_response(200)
            self.send_header('Content-Type', 'video/webm')
            self.send_header('Content-Length', str(len(self.video)))
            self.end_headers()
            self.wfile.write(self.video)
            return
        if url.path == '/api/episode-diagnostics':
            return self._json({'available': False, 'reason': 'fixture: no diagnostic artifact'})
        if url.path == '/api/launch/jobs' and q.get('benchmark') == ['b1k2026']:
            self.selected_reads.append(q)
            jobs = []
            for job in JOBS:
                if q.get('job_id', [job['id']])[0] != job['id']:
                    continue
                keys = job['native_episode_keys']
                videos = [k.replace('json/', 'videos/').replace('.json', '.mp4') for k in keys]
                jobs.append(dict(job, research_denominator_eligible=True, engineering_smoke=False,
                    policy_identity={**job['policy_identity'], 'training_identity': dict(
                        complete=True, run_id='fixture', version=job['version'], checkpoint_sha256='a'*64)},
                    native_metrics=[dict(m, valid=True, time={}, legacy_task_progress=None) for m in job['native_metrics']],
                    catalog_only=q.get('view') == ['catalog'], artifacts=[] if 'view' in q else
                    [dict(path=v,url='/api/launch/artifact?'+urlencode(dict(run=job['id'],path=v))) for v in videos]))
            return self._json(dict(jobs=jobs, device_errors={}))
        return super().do_GET()


def run():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d)/'video.webm'
        subprocess.run(['ffmpeg','-loglevel','error','-f','lavfi','-i','color=black:s=80x64:r=8',
                        '-t','12','-c:v','libvpx','-threads','1',str(f)],check=True)
        Viewer.video = f.read_bytes()
    with ThreadingHTTPServer(('127.0.0.1',0), Viewer) as http, sync_playwright() as pw:
        server = threading.Thread(target=http.serve_forever, daemon=True)
        server.start()
        try:
            browser = pw.chromium.launch(executable_path=os.environ.get('PAPER_TEST_CHROMIUM'),
                args=['--no-sandbox','--disable-dev-shm-usage'])
            page = browser.new_page(viewport={'width':1000, 'height':680})
            base = f'http://127.0.0.1:{http.server_port}'
            page.route('**/*',lambda r:r.continue_() if r.request.url.startswith(base+'/') else r.abort())
            target = dict(type='eval', benchmark='b1k2026',run=JOBS[0]['id'])
            page.goto(base+'/?'+urlencode(dict(benchmark='b1k2026',page='results',lineage_target=json.dumps(target))))
            page.locator('#diagnostic-episode-strip button').nth(1).click()
            page.locator('[data-diag-tab="visual"]').click()
            page.wait_for_function("document.querySelector('#video-player').readyState>=2")
            # Let the initial user-triggered detail hydration settle, then start video.
            page.wait_for_load_state('networkidle')
            page.evaluate("""async()=>{const v=document.getElementById('video-player');
               window.viewerV=v;v.muted=true;v.currentTime=1;await v.play();
               window.scrollTo(0,500);window.viewerScroll=scrollY;}""")
            reads = len(Viewer.selected_reads)
            page.evaluate("""()=>{for(let i=0;i<4;i++)pollVisibleWorkbench(true);
                document.dispatchEvent(new Event('visibilitychange'));}""")
            page.wait_for_timeout(5200)  # includes a real 5 s periodic tick
            state = page.evaluate("""()=>({same:viewerV===document.querySelector('#video-player'),
               playing:!viewerV.paused,time:viewerV.currentTime, scroll:scrollY,oldScroll:viewerScroll,
               src:viewerV.src,tab:document.querySelector('[data-diag-tab="visual"]').getAttribute('aria-pressed'),
               episode:document.querySelector('#diagnostic-episode-strip [aria-pressed="true"]').textContent})""")
            assert len(Viewer.selected_reads)==reads, Viewer.selected_reads
            assert state['same'] and state['playing'] and state['time']>2 and state['tab']=='true', state
            assert state['oldScroll']>0 and state['scroll']==state['oldScroll'] and '2' in state['episode'],state
            assert '302' in state['src'], state
            page.locator('#result-refresh').click()
            page.wait_for_function("document.querySelector('#video-player').src.includes('302')")
            assert len(Viewer.selected_reads)>reads
            browser.close()
            print('PASS: terminal episode 2, video, scroll and visual tab survived polling; manual refresh works')
        finally:
            http.shutdown()
            server.join()


if __name__=='__main__':
    run()
