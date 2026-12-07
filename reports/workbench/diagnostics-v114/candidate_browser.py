"""Real Firefox against an isolated candidate HTTP view of authentic archives.

Production GETs are proxied read-only; the candidate HTML and the copied
8187 unit presentation are explicitly served by this test server, NOT 8765.
All writes are rejected. No GPU, model, simulation or evaluation is started.
"""
import base64
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from inference_evaluation_browser import Browser
from workbench.artifacts.episode_diagnostics import read, image


def main():
    evidence=json.loads((OUT/'real-archives.json').read_text())
    actual=next(r for r in evidence['rows'] if r['source_episode_id']==8187)
    candidate=OUT/'candidate/workbench/ui/result_viewer.html'
    clone=Path(actual['isolated_directory'])
    requests=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):self.send_error(405,'Read-only acceptance server')
        def do_GET(self):
            parsed=urlparse(self.path);q={k:v[0] for k,v in parse_qs(parsed.query).items()}
            try:
                if parsed.path=='/':
                    body=candidate.read_bytes();kind='text/html; charset=utf-8';status=200;headers={}
                elif parsed.path.startswith('/api/episode-diagnostics') and all(q.get(k)==v for k,v in actual['target'].items()):
                    if parsed.path.endswith('/image'):
                        body=image(clone,actual['row'],q['frame']);kind='image/png'
                    else:
                        body=json.dumps(read(clone,actual['row']),ensure_ascii=False).encode();kind='application/json; charset=utf-8'
                    status=200;headers={}
                else:
                    extra={'Range':self.headers['Range']} if self.headers.get('Range') else {}
                    with urlopen(Request('http://127.0.0.1:8765'+self.path,headers=extra),timeout=40) as response:
                        body=response.read();status=response.status;kind=response.headers.get('Content-Type','application/octet-stream')
                        headers={k:response.headers[k] for k in ('Content-Range','Accept-Ranges') if response.headers.get(k)}
                self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
                for k,v in headers.items():self.send_header(k,v)
                self.end_headers();self.wfile.write(body)
                if parsed.path.startswith('/api/episode-diagnostics'):
                    requests.append(dict(path=self.path,status=status))
            except (BrokenPipeError, ConnectionResetError):
                pass  # Browser navigation cancelled this read-only response.
            except Exception as exc:
                self.send_error(502,str(exc))
    http=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{http.server_port}'
    checks=[]
    with tempfile.TemporaryDirectory(prefix='v114-candidate-firefox-') as profile:
        process=subprocess.Popen(['/usr/bin/firefox','--headless','--no-remote','--marionette','--profile',profile],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:b=Browser();break
                except OSError:time.sleep(.1)
            else:raise RuntimeError('Firefox unavailable')
            b.command('WebDriver:NewSession',{'capabilities':{}})
            b.command('WebDriver:Navigate',{'url':base+'/?benchmark=b1k2026&page=results'})
            b.wait('return !!window.workbenchResults?.current()')
            assert len(requests)==0
            b.js("window.v114Selected=false;window.benchmarkWorkbench.selectRun({run:'8da3174da770'}).then(()=>window.v114Selected=true)")
            b.wait('return window.v114Selected===true')
            predicate="e=>e._diagnostic_run==='b1k2026/8da3174da770'&&(e._diagnostic_episode_key||e._annotation_key).replace(/^native:/,'')==="+json.dumps(actual['unit_id'])
            b.wait('return window.workbenchResults.current()._episodes.some('+predicate+')')
            index=b.js('return window.workbenchResults.current()._episodes.find('+predicate+').episode_index')
            b.js(f'chooseEpisode({index},false)')
            b.wait("return diagnosticSelection?.loaded===true&&!!$('episode-diagnostic-body').querySelector('svg path')")
            assert b.js("return $('episode-diagnostic-panel').tagName==='SECTION'&&!$('episode-diagnostic-panel').hidden&&!$('episode-diagnostic-overview').hidden")
            assert b.js("return $('episode-diagnostic-body').textContent.includes('夹爪参考距离未采集')&&!$('episode-diagnostic-body').querySelector('select')")
            target=b.js("const r=window.workbenchResults.current(),e=r._episodes.find("+predicate+");return {group:r._logical_batch,folder:r._folder,target:diagnosticTarget(r,e),note:episodeTarget(r,e)}")
            assert target['target']==actual['target']
            for width,height in ((1440,900),(1920,1080)):
                b.command('WebDriver:SetWindowRect',{'x':0,'y':0,'width':width,'height':height})
                delta=b.js('return {w:outerWidth-innerWidth,h:outerHeight-innerHeight}')
                b.command('WebDriver:SetWindowRect',{'width':width+delta['w'],'height':height+delta['h']})
                for tab in ('behavior','visual','network'):
                    b.js("document.querySelector('[data-diag-tab="+tab+"]').click()")
                    if tab=='visual':
                        b.wait("return $('episode-diagnostic-body').querySelectorAll('img').length===3&&Array.from($('episode-diagnostic-body').querySelectorAll('img')).every(i=>i.complete&&i.naturalWidth===224)")
                        for query in ('global','left_arm','right_arm'):
                            for mode in ('original','semantic','fused'):
                                b.js('diagnosticSelection.query='+json.dumps(query)+';diagnosticSelection.mode='+json.dumps(mode)+';diagnosticSelection.draw()')
                                b.wait("return $('episode-diagnostic-body').querySelectorAll('img').length===3&&Array.from($('episode-diagnostic-body').querySelectorAll('img')).every(i=>i.complete&&i.naturalWidth===224)")
                                decoded=b.js("return Array.from($('episode-diagnostic-body').querySelectorAll('img')).map(i=>({url:i.currentSrc,width:i.naturalWidth,height:i.naturalHeight}))")
                                assert len({i['url'] for i in decoded})==3
                                for im in decoded:
                                    with urlopen(im['url'],timeout=20) as response:
                                        content=response.read();assert response.status==200
                                    fid=parse_qs(urlparse(im['url']).query)['frame'][0]
                                    expected=next(f['sha256'] for f in actual['frames'] if f['id']==fid)
                                    assert hashlib.sha256(content).hexdigest()==expected
                        assert b.js("return $('episode-diagnostic-body').textContent.includes('Step 0 · 1/1')&&$('episode-diagnostic-body').querySelector('input[type=range]').disabled")
                        b.js("diagnosticSelection.query='global';diagnosticSelection.mode='fused';diagnosticSelection.draw()")
                        b.wait("return Array.from($('episode-diagnostic-body').querySelectorAll('img')).every(i=>i.complete&&i.naturalWidth===224)")
                    if tab=='network':
                        for component in ('raw_delta','effective_delta','native_velocity'):
                            b.js('diagnosticSelection.flow='+json.dumps(component)+';diagnosticSelection.draw()')
                            if component=='effective_delta':
                                assert b.js("return Array.from($('episode-diagnostic-body').querySelectorAll('.diag-bar-value')).every(e=>e.textContent==='0.000')&&Array.from($('episode-diagnostic-body').querySelectorAll('.diag-bar-fill')).every(e=>e.style.width==='0%')")
                        b.js("diagnosticSelection.flow='effective_delta';diagnosticSelection.draw()")
                    layout=b.js("return {width:innerWidth,height:innerHeight,scrollWidth:document.documentElement.scrollWidth,clientWidth:document.documentElement.clientWidth,video:$('video-player').getBoundingClientRect().width,diagnostics:$('episode-diagnostic-panel').getBoundingClientRect().width,text:$('episode-diagnostic-body').textContent}")
                    assert layout['scrollWidth']<=layout['clientWidth']+1
                    b.js("$('pane-media').scrollIntoView({block:'start'})")
                    shot=b.command('WebDriver:TakeScreenshot',{'id':None,'full':False,'scroll':False})['value']
                    path=OUT/f'candidate-{width}x{height}-{tab}.png';path.write_bytes(base64.b64decode(shot))
                    checks.append(dict(viewport=[width,height],tab=tab,layout=layout,screenshot=str(path),isolated_candidate=True))
                    print('Firefox candidate',width,height,tab,'passed',flush=True)
            # Switch within the genuine logical group; the other member is
            # still served by the unchanged live legacy API, not our clone.
            other=next(r for r in evidence['rows'] if r['source_episode_id']==8182)
            other_predicate='e=>e._diagnostic_run==='+json.dumps(other['target']['run'])+'&&(e._diagnostic_episode_key||e._annotation_key).replace(/^native:/,\'\')==='+json.dumps(other['unit_id'])
            other_index=b.js('return window.workbenchResults.current()._episodes.find('+other_predicate+').episode_index')
            b.js(f'chooseEpisode({other_index},false)')
            b.wait('return diagnosticSelection?.loaded===true&&diagnosticSelection.target.run==='+json.dumps(other['target']['run']))
            assert b.js("return !$('episode-diagnostic-body').querySelector('img')&&$('episode-diagnostic-body').textContent.includes('物体抬升')")
            other_target=b.js('const r=window.workbenchResults.current(),e=r._episodes.find('+other_predicate+');return {diagnostic:diagnosticTarget(r,e),note:episodeTarget(r,e)}')
            assert other_target['diagnostic']==other['target'] and other_target['note']['run']==other['target']['run']
            b.js(f'chooseEpisode({index},false)')
            b.wait("return diagnosticSelection?.loaded===true&&diagnosticSelection.target.run==='b1k2026/8da3174da770'")
            checks.append(dict(logical_group_member_switch=other_target,back_to=target['target'],stale_images=False))
            b.wait("return $('video-player').readyState>=2&&!$('video-player').error")
            video=b.js("return {url:$('video-player').currentSrc,width:$('video-player').videoWidth,height:$('video-player').videoHeight}")
            with urlopen(Request(video['url'],headers={'Range':'bytes=0-1023'}),timeout=20) as response:
                assert response.status==206 and len(response.read())==1024
                video['http']=206
            for benchmark in ('b1k','libero','b1k2026'):
                b.command('WebDriver:Navigate',{'url':base+'/?benchmark='+benchmark+'&page=results'})
                b.wait('return window.benchmarkWorkbench?.current()==='+json.dumps(benchmark))
                b.wait("return document.readyState==='complete'")
                assert b.js("return performance.getEntriesByType('resource').filter(e=>e.name.includes('/api/episode-diagnostics')).length")==0
            b.command('WebDriver:Refresh')
            b.wait("return document.readyState==='complete'&&!!window.workbenchResults?.current()")
            assert b.js("return performance.getEntriesByType('resource').filter(e=>e.name.includes('/api/episode-diagnostics')).length")==0
            (OUT/'candidate-browser.json').write_text(json.dumps(dict(checks=checks,target=target,video=video,
                requests=requests,production=False,isolated_clone=True,refresh_diagnostic_requests=0,
                benchmark_switch_diagnostic_requests=0),ensure_ascii=False,indent=2)+'\n')
            b.command('Marionette:Quit',{'flags':['eForceQuit']})
        finally:
            if process.poll() is None:process.terminate()
            process.wait(timeout=10)
            http.shutdown();http.server_close();thread.join(timeout=3)


if __name__=='__main__':main()
