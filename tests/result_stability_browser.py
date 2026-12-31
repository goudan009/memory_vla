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
    archived = {'old': '<img src=x onerror=alert(1)> & "历史"'}
    archive_writes = []
    catalog_started = threading.Event()
    catalog_release = threading.Event()
    hold_catalog = False
    partial_detail = False
    reverse_order = False

    def do_POST(self):
        if self.path != '/api/workbench/evaluation-display-archive':
            return self._json({'error': 'Fixture rejects other writes'}, 405)
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.archive_writes.append(body)
        key = JOBS[0]['id']
        if body['job_ids'] != [key]:
            return self._json({'error': 'Unexpected ID'}, 400)
        entries = {}
        if body['operation'] == 'archive':
            self.archived[key] = body['reason']
            entries[key] = dict(job_id=key, reason=body['reason'])
        else:
            del self.archived[key]
        self._json(dict(operation=body['operation'], changed=[key], unchanged=[], skipped={},
                        total=len(self.archived), entries=entries))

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
            for job in [*JOBS, dict(JOBS[0], id='old', display_evaluation_name='eval003')]:
                if q.get('job_id', [job['id']])[0] != job['id']:
                    continue
                if self.reverse_order:
                    job = dict(job, native_episode_keys=job['native_episode_keys'][::-1],
                               native_metrics=job['native_metrics'][::-1])
                keys = job['native_episode_keys']
                videos = [k.replace('json/', 'videos/').replace('.json', '.mp4') for k in keys]
                jobs.append(dict(job, display_archived=job['id'] in self.archived,
                    display_archive_reason=self.archived.get(job['id']),
                    research_denominator_eligible=True, engineering_smoke=False,
                    policy_identity={**job['policy_identity'], 'training_identity': dict(
                        complete=True, run_id='fixture', version=job['version'], checkpoint_sha256='a'*64)},
                    native_metrics=[dict(m, valid=True, time={}, legacy_task_progress=None) for m in job['native_metrics']],
                    catalog_only=q.get('view') == ['catalog'], artifacts=[] if 'view' in q or self.partial_detail else
                    [dict(path=v,url='/api/launch/artifact?'+urlencode(dict(run=job['id'],path=v))) for v in videos]))
            if self.hold_catalog and 'job_id' not in q:
                self.catalog_started.set()
                self.catalog_release.wait(timeout=10)
            return self._json(dict(jobs=jobs, device_errors={}))
        return super().do_GET()


def run():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d)/'video.webm'
        subprocess.run(['ffmpeg','-loglevel','error','-f','lavfi','-i','color=black:s=80x64:r=8',
                        '-t','45','-c:v','libvpx','-threads','1',str(f)],check=True)
        Viewer.video = f.read_bytes()
    with ThreadingHTTPServer(('127.0.0.1',0), Viewer) as http, sync_playwright() as pw:
        server = threading.Thread(target=http.serve_forever, daemon=True)
        server.start()
        try:
            browser = pw.chromium.launch(executable_path=os.environ.get('PAPER_TEST_CHROMIUM'),
                args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
            page = browser.new_page(viewport={'width':1000, 'height':680})
            errors = []
            page.on('pageerror', lambda e: errors.append(str(e)))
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
            assert '2次评估' in page.locator('#run-count').inner_text()
            assert page.get_by_role('checkbox', name='显示已归档（1）').is_visible()
            page.evaluate("""()=>{window.mediaEvents=[];
                for(const event of ['loadstart','pause','emptied','seeking'])
                    viewerV.addEventListener(event,()=>mediaEvents.push(event));}""")
            Viewer.hold_catalog = True
            page.expose_function('catalogStarted', Viewer.catalog_started.is_set)
            page.evaluate("()=>{window.inFlight=manualResultRefresh()}")
            page.wait_for_function("()=>window.catalogStarted()", timeout=3000)
            page.get_by_role('button', name='归档', exact=True).click()
            page.get_by_role('checkbox', name='显示已归档（2）').wait_for()
            Viewer.hold_catalog = False
            Viewer.catalog_release.set()
            page.evaluate("()=>inFlight")
            assert len(Viewer.selected_reads)>reads
            assert '1次评估' in page.locator('#run-count').inner_text()
            toggle = page.locator('#result-show-archived')
            toggle.check()
            assert '3次评估' in page.locator('#run-count').inner_text()
            assert page.locator('.result-round-card').filter(has_text='已归档').count() == 2
            toggle.uncheck()
            page.get_by_role('button', name='取消归档', exact=True).click()
            page.get_by_role('checkbox', name='显示已归档（1）').wait_for()
            assert '2次评估' in page.locator('#run-count').inner_text()
            page.evaluate("()=>manualResultRefresh()")
            playback = page.evaluate("""()=>({same:viewerV===document.querySelector('#video-player'),
                playing:!viewerV.paused, time:viewerV.currentTime, src:viewerV.src, events:mediaEvents,
                id:workbenchResults.current()._raw.id,
                tab:document.querySelector('[data-diag-tab="visual"]').getAttribute('aria-pressed')})""")
            assert playback['same'] and playback['playing'] and playback['time'] > state['time'], playback
            assert playback['src'] == state['src'] and playback['events'] == [], playback
            assert playback['id'] == JOBS[0]['id'] and playback['tab'] == 'true', playback
            assert [w['operation'] for w in Viewer.archive_writes] == ['archive','unarchive']
            print('Playback across archive, stale catalog, toggle, undo and refresh:', state['time'], playback)
            for query in [dict(job_id='old'), dict(lineage_target=json.dumps({**target,'run':'old'}))]:
                page.goto(base+'/?'+urlencode(dict(benchmark='b1k2026',page='results',**query)))
                page.get_by_role('button', name='取消归档', exact=True).wait_for()
                assert page.evaluate('()=>workbenchResults.current()._raw.id') == 'old'
                assert '2次评估' in page.locator('#run-count').inner_text()
                assert not toggle.is_checked()
                reason = page.locator('#result-archive-reason')
                assert Viewer.archived['old'] in reason.inner_text() and not reason.locator('img').count()
            page.wait_for_function("document.querySelector('#video-player').readyState>=2")
            page.evaluate("""async()=>{const v=window.pausedVideo=document.querySelector('#video-player');
                window.pausedSrc=v.src;v.muted=true;await v.play();}""")
            page.wait_for_function("pausedVideo.currentTime > 0.25")
            paused_at = page.evaluate("()=>{pausedVideo.pause();return pausedVideo.currentTime;}")
            for partial in [True,False]:
                Viewer.partial_detail = partial
                Viewer.reverse_order = not partial
                page.evaluate("()=>manualResultRefresh()")
                toggle.check()
                toggle.uncheck()
                paused = page.evaluate("""()=>({same:pausedVideo===document.querySelector('#video-player'),
                  paused:pausedVideo.paused, time:pausedVideo.currentTime, sameSrc:pausedVideo.src===pausedSrc})""")
                assert paused == dict(same=True, paused=True, time=paused_at, sameSrc=True), paused
            assert not errors, errors
            browser.close()
            print('PASS: archive counts, direct links, safe reason, playback, paused refresh and reordered episodes')
        finally:
            Viewer.catalog_release.set()
            http.shutdown()
            server.join()


if __name__=='__main__':
    run()
