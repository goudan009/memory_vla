"""Read-only real Firefox acceptance of every V112 published heatmap."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from inference_evaluation_browser import Browser

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/workbench/diagnostics-v112'


def main():
    publication = json.loads((OUT / 'publication.json').read_text())
    checks = []
    with tempfile.TemporaryDirectory(prefix='v112-real-firefox-') as profile:
        process = subprocess.Popen(['/usr/bin/firefox', '--headless', '--no-remote', '--marionette',
                                    '--profile', profile, '--width', '1440', '--height', '1100'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    b = Browser(); break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError('Firefox unavailable')
            b.command('WebDriver:NewSession', {'capabilities': {}})
            b.command('WebDriver:Navigate', {'url': 'http://127.0.0.1:8765/?benchmark=b1k2026&page=results'})
            b.wait('return !!window.workbenchResults?.current()')
            assert b.js("return performance.getEntriesByType('resource').filter(e=>e.name.includes('/api/episode-diagnostics')).length") == 0
            for row in publication['rows']:
                job, unit = row['job_id'], row['unit_id']
                b.js("window.v112Select=false;window.benchmarkWorkbench.selectRun({run:" + json.dumps(job) + "}).then(()=>window.v112Select=true)")
                b.wait('return window.v112Select===true')
                # Choose exact stable unit and real source job, not the first
                # member or the logical batch's display ordinal.
                predicate = "e=>e._diagnostic_run===" + json.dumps('b1k2026/' + job) + "&&(e._diagnostic_episode_key||e._annotation_key).replace(/^native:/,'')===" + json.dumps(unit)
                b.wait('return window.workbenchResults.current()?._episodes?.some(' + predicate + ')')
                index = b.js('return window.workbenchResults.current()._episodes.find(' + predicate + ').episode_index')
                b.js(f'chooseEpisode({index},false)')
                b.wait("return !$('episode-diagnostic-panel').hidden&&!$('episode-diagnostic-panel').open")
                selection = b.js("const r=window.workbenchResults.current(),e=mediaEpisodes(r).find(e=>e.episode_index===" + str(index) + ");return {group:r._logical_batch||null,folder:r._folder,target:diagnosticTarget(r,e)}")
                assert selection['target'] == row['target']
                b.js("$('episode-diagnostic-panel').open=true")
                b.wait("return $('episode-diagnostic-status').textContent==='已采集'")
                with urlopen('http://127.0.0.1:8765/api/episode-diagnostics?' + urlencode(row['target']), timeout=30) as response:
                    data = json.load(response); assert response.status == 200
                assert data['identity'] == row['identity']
                assert len(data['frames']) == row['published']['total_pngs']
                assert b.js("return !!$('episode-diagnostic-body').querySelector('svg polyline')")
                decoded = []
                manifest = json.loads(Path(row['published']['manifest']).read_text())
                for frame in data['frames']:
                    b.js("const p=$('episode-diagnostic-body').querySelector('select');p.value=" + json.dumps(frame['id']) + ";p.dispatchEvent(new Event('change'));$('episode-diagnostic-body').querySelector('img').scrollIntoView({block:'center'})")
                    expected = urlencode(dict(row['target'], frame=frame['id']))
                    b.wait("const i=$('episode-diagnostic-body').querySelector('img');return i?.complete&&i.naturalWidth>0&&new URL(i.currentSrc).searchParams.get('frame')===" + json.dumps(frame['id']))
                    state = b.js("const i=$('episode-diagnostic-body').querySelector('img');return {url:i.currentSrc,width:i.naturalWidth,height:i.naturalHeight,label:$('episode-diagnostic-body').querySelector('select').selectedOptions[0].textContent}")
                    with urlopen(state['url'], timeout=20) as response:
                        body = response.read(); assert response.status == 200 and body.startswith(b'\x89PNG\r\n\x1a\n')
                    expected_sha = next(f['sha256'] for f in manifest['frames'] if f['id'] == frame['id'])
                    assert hashlib.sha256(body).hexdigest() == expected_sha
                    decoded.append(dict(frame=frame['id'], http=200, sha256=expected_sha, browser=state))
                    if 'right_arm' in frame['id'] and frame['id'].endswith('v112'):
                        shot = b.command('WebDriver:TakeScreenshot', {'id': None, 'full': False, 'scroll': False})['value']
                        (OUT / f"{row['source_episode_id']}-heatmap-live.png").write_bytes(base64.b64decode(shot))
                b.wait("return $('video-player').readyState>=2&&!$('video-player').error")
                media = b.js("const v=$('video-player');return {url:v.currentSrc,width:v.videoWidth,height:v.videoHeight,error:v.error?.code||null}")
                with urlopen(Request(media['url'], headers={'Range': 'bytes=0-1023'}), timeout=20) as response:
                    assert response.status == 206 and len(response.read()) == 1024
                    media['http'] = 206; media['content_range'] = response.headers['Content-Range']
                assert media['width'] == 672 and media['height'] == 448 and media['error'] is None
                checks.append(dict(source_episode_id=row['source_episode_id'], job_id=job, unit_id=unit,
                                   selection=selection, api_http=200, decoded=decoded, media=media))
                print('REAL Firefox', row['source_episode_id'], len(decoded), 'PNG decoded, original video206', flush=True)
            # Non-lambda0 historical model must not inherit the group's images.
            b.js("window.v112Select=false;window.benchmarkWorkbench.selectRun({run:'0f40e7c54a44'}).then(()=>window.v112Select=true)")
            b.wait('return window.v112Select===true')
            index = b.js("return window.workbenchResults.current()._episodes.find(e=>e._diagnostic_run==='b1k2026/0f40e7c54a44').episode_index")
            b.js(f'chooseEpisode({index},false)')
            b.js("$('episode-diagnostic-panel').open=true")
            b.wait("return $('episode-diagnostic-status').textContent==='已采集'")
            assert b.js("return !$('episode-diagnostic-body').querySelector('img')&&$('episode-diagnostic-body').textContent.includes('本回合未发布视觉')")
            for benchmark in ('b1k', 'libero', 'b1k2026'):
                b.command('WebDriver:Navigate', {'url': 'http://127.0.0.1:8765/?benchmark=' + benchmark + '&page=results'})
                b.wait('return window.benchmarkWorkbench?.current()===' + json.dumps(benchmark))
                b.wait("return document.readyState==='complete'")
                assert b.js("return performance.getEntriesByType('resource').filter(e=>e.name.includes('/api/episode-diagnostics')).length") == 0
            b.command('WebDriver:Refresh')
            b.wait("return document.readyState==='complete'&&!!window.workbenchResults?.current()")
            assert b.js("return performance.getEntriesByType('resource').filter(e=>e.name.includes('/api/episode-diagnostics')).length") == 0
            (OUT / 'live-browser.json').write_text(json.dumps(dict(rows=checks, historical_v00_no_images=True,
                benchmark_switch_diagnostic_requests=0, refresh_diagnostic_requests=0,
                response_interception=False), ensure_ascii=False, indent=2) + '\n')
            b.command('Marionette:Quit', {'flags': ['eForceQuit']})
        finally:
            if process.poll() is None: process.terminate()
            process.wait(timeout=10)


if __name__ == '__main__':
    main()
