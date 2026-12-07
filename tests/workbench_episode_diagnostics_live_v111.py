"""Explicit real-8765 Firefox acceptance; no fixtures or write requests."""
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from inference_evaluation_browser import Browser

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/workbench/diagnostics-v111'


def main():
    checks = []
    with tempfile.TemporaryDirectory(prefix='v111-real-firefox-') as profile:
        process = subprocess.Popen(['/usr/bin/firefox','--headless','--no-remote','--marionette',
            '--profile',profile,'--width','1440','--height','1100'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try: b = Browser(); break
                except OSError: time.sleep(.1)
            else: raise RuntimeError('Firefox unavailable')
            b.command('WebDriver:NewSession', {'capabilities': {}})
            b.command('WebDriver:Navigate', {'url':'http://127.0.0.1:8765/?benchmark=b1k2026&page=results'})
            b.wait('return !!window.workbenchResults?.current()')
            assert b.js("return performance.getEntriesByType('resource').filter(e=>e.name.includes('/api/episode-diagnostics')).length") == 0
            for job in ('0f40e7c54a44', 'e4042735121f', '8da3174da770'):
                b.js("window.v111Select=false;window.benchmarkWorkbench.selectRun({run:"+json.dumps(job)+"}).then(()=>window.v111Select=true)")
                b.wait('return window.v111Select===true')
                b.wait("return window.workbenchResults.current()?._episodes?.some(e=>(e._diagnostic_run||window.workbenchResults.current()._folder)==="+json.dumps('b1k2026/'+job)+")")
                index=b.js("const r=window.workbenchResults.current();return r._episodes.find(e=>(e._diagnostic_run||r._folder)==="+json.dumps('b1k2026/'+job)+").episode_index")
                b.js(f'chooseEpisode({index},false)')
                assert b.js("return !$('episode-diagnostic-panel').hidden&&!$('episode-diagnostic-panel').open")
                selection=b.js("const r=window.workbenchResults.current(),e=mediaEpisodes(r).find(e=>e.episode_index==="+str(index)+");return {group:r._logical_batch||null,folder:r._folder,target:diagnosticTarget(r,e),episode:e}")
                assert selection['target']['run']=='b1k2026/'+job
                b.js("$('episode-diagnostic-panel').open=true")
                b.wait("return $('episode-diagnostic-status').textContent==='已采集'")
                state=b.js("return {text:$('episode-diagnostic-body').textContent,svg:!!$('episode-diagnostic-body').querySelector('svg polyline'),requests:performance.getEntriesByType('resource').filter(e=>e.name.includes('/api/episode-diagnostics')).map(e=>({url:e.name,status:e.responseStatus})),media:{url:$('video-player').currentSrc,width:$('video-player').videoWidth,height:$('video-player').videoHeight,error:$('video-player').error?.code||null}}")
                url='http://127.0.0.1:8765/api/episode-diagnostics?'+urlencode(selection['target'])
                with urlopen(url, timeout=20) as response:
                    data=json.load(response); assert response.status==200
                assert str(data['summary']['control_steps']) in state['text']
                assert state['svg'] and '未采集' in state['text']
                assert data['identity']['unit_id'] in selection['target']['episode_key']
                assert data['summary']['bag_max_lift_m'] is not None
                if job=='8da3174da770':
                    assert len(data['frames'])==1 and data['summary']['control_hz']==30
                    b.wait("return !!$('episode-diagnostic-body').querySelector('img')?.complete&&$('episode-diagnostic-body').querySelector('img').naturalWidth>0")
                    image_url=b.js("return $('episode-diagnostic-body').querySelector('img').src")
                    with urlopen(image_url,timeout=10) as response:
                        png=response.read();assert response.status==200 and png.startswith(b'\x89PNG\r\n\x1a\n')
                    import hashlib
                    assert hashlib.sha256(png).hexdigest()=='9adf24a884b6e0bd927538d3f1b3267dd0c5193d79271c6a1ce260de97b64740'
                    state['decoded_frame']=True
                b.wait("return $('video-player').readyState>=2&&!$('video-player').error")
                media=b.js("const v=$('video-player');return {url:v.currentSrc,width:v.videoWidth,height:v.videoHeight,error:v.error?.code||null}")
                with urlopen(Request(media['url'],headers={'Range':'bytes=0-1023'}),timeout=10) as response:
                    assert response.status==206 and len(response.read())==1024
                    media['http']=response.status;media['content_range']=response.headers['Content-Range']
                assert media['width']==672 and media['height']==448 and media['error'] is None
                screenshot=b.command('WebDriver:TakeScreenshot',{'id':None,'full':False,'scroll':False})['value']
                (OUT/(job+'-live.png')).write_bytes(base64.b64decode(screenshot))
                checks.append(dict(job=job,selection=selection,browser=state,media=media,
                    identity=data['identity'],summary=data['summary'],frame_count=len(data['frames'])))
                print('real browser passed',job,data['summary']['control_steps'], flush=True)
            # Real benchmark switching, without replacing any network responses.
            for benchmark in ('b1k','libero','b1k2026'):
                b.command('WebDriver:Navigate',{'url':'http://127.0.0.1:8765/?benchmark='+benchmark+'&page=results'})
                b.wait('return window.benchmarkWorkbench?.current()==='+json.dumps(benchmark))
                b.wait('return document.readyState===\'complete\'')
                assert b.js("return performance.getEntriesByType('resource').filter(e=>e.name.includes('/api/episode-diagnostics')).length")==0
                checks.append(dict(benchmark=benchmark,diagnostic_requests=0))
            b.command('WebDriver:Refresh')
            b.wait('return document.readyState===\'complete\'&&!!window.workbenchResults?.current()')
            assert b.js("return performance.getEntriesByType('resource').filter(e=>e.name.includes('/api/episode-diagnostics')).length")==0
            checks.append(dict(refresh_diagnostic_requests=0))
            (OUT/'live-browser.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
            b.command('Marionette:Quit',{'flags':['eForceQuit']})
        finally:
            if process.poll() is None: process.terminate()
            process.wait(timeout=10)


if __name__=='__main__': main()
