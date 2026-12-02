"""GET-only browser measurements. Cold clears Firefox HTTP cache; hot repeats in place."""
import argparse
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import threading
import time

from ui_acceptance_browser import Browser, ReadOnlyProxy, AcceptanceFixture, ready


@contextmanager
def browser():
    with tempfile.TemporaryDirectory(prefix='acceptance-perf-') as profile:
        process=subprocess.Popen(['/usr/bin/firefox','--headless','--no-remote','--marionette',
            '--remote-allow-system-access','--profile',profile,'--width','1440','--height','1000'],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    b=Browser();break
                except OSError:time.sleep(.1)
            b.command('WebDriver:NewSession',{'capabilities':{}})
            yield b
        finally:
            process.terminate();process.wait(timeout=20)


def clear_cache(b):
    b.command('Marionette:SetContext',{'value':'chrome'})
    try:
        b.command('WebDriver:ExecuteScript',{'script':'Services.cache2.clear();return true;',
            'args':[],'newSandbox':False,'sandbox':None})
    finally:
        b.command('Marionette:SetContext',{'value':'content'})


def settle(b,script):
    b.js('window.measureDone=false;window.measureError=null;window.measureStart=performance.now();'+
         'Promise.resolve().then(async()=>{'+script+'}).then(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))))'+
         '.catch(e=>measureError=String(e)).finally(()=>{window.measureMs=performance.now()-measureStart;measureDone=true})')
    deadline=time.monotonic()+60
    while not b.js('return window.measureDone'):
        if time.monotonic()>=deadline:raise AssertionError('Operation did not complete within 60s')
        time.sleep(.1)
    if b.js('return window.measureError'):raise RuntimeError(b.js('return window.measureError'))
    return b.js('return window.measureMs')


SWITCH={
    'experiment':"const nodes=[...document.querySelectorAll('[data-rg-kind=train]')];if(nodes.length<2)throw Error('fewer than two training records');nodes[1].dispatchEvent(new MouseEvent('click',{bubbles:true}));",
    'training':"const rows=[...document.querySelectorAll('[data-job]')];if(rows.length<2)throw Error('fewer than two training records');await rows[1].onclick();while(!document.getElementById('train-detail-loading').hidden)await new Promise(r=>setTimeout(r,20));",
    'launch':"const rows=launchTreeRows.filter(r=>r.kind==='eval');if(rows.length<2)throw Error('fewer than two evaluation records');await workbenchNavigation.select({type:'launch-job',benchmark:benchmarkWorkbench.current(),run:rows[1].j.id,device:rows[1].j.device});",
    'results':"if(runs.length<2)throw Error('fewer than two evaluation records');workbenchResults.select(runs[1]._folder);",
    'registry':"const d=document.getElementById('registry-frame').contentDocument,rows=d.querySelectorAll('[data-resource]');if(rows.length<2)throw Error('fewer than two resource records');rows[1].click();"
}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--pages',nargs='+',choices=list(SWITCH),default=list(SWITCH))
    parser.add_argument('--output',default='/tmp/memory-vla-ui-acceptance/performance')
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    handler=ReadOnlyProxy if args.live else AcceptanceFixture
    http=ThreadingHTTPServer(('127.0.0.1',0),handler)
    threading.Thread(target=http.serve_forever,daemon=True).start()
    base=f'http://127.0.0.1:{http.server_port}'
    samples=[]
    try:
        with browser() as b:
            b.command('WebDriver:Navigate',{'url':base+'/__acceptance__'})
            clear_cache(b)  # Fail explicitly if browser cache control is unavailable.
            for page in args.pages:
                path='/workbench?benchmark=b1k2026' if page=='experiment' else '/?benchmark=b1k2026&page='+page
                for iteration in range(3):
                    for cache in ('cold','hot'):
                        if cache=='cold':clear_cache(b)
                        requests=handler.starts if args.live else handler.reads
                        start=len(requests)
                        started=time.monotonic()
                        record=dict(page=page,cache=cache,iteration=iteration+1)
                        try:
                            b.command('WebDriver:Navigate',{'url':base+path})
                            ready(b,page)
                            b.js('window.paintReady=false;requestAnimationFrame(()=>requestAnimationFrame(()=>paintReady=true))')
                            b.wait('return window.paintReady')
                            record['load_ms']=round((time.monotonic()-started)*1000,2)
                            record['navigation']=b.js("const n=performance.getEntriesByType('navigation')[0];return {dom:n.domContentLoadedEventEnd,load:n.loadEventEnd,bytes:n.transferSize}")
                            record['paint']=b.js("return performance.getEntriesByType('paint').map(p=>({name:p.name,ms:p.startTime}))")
                            record['fcp_ms']=next((p['ms'] for p in record['paint'] if p['name']=='first-contentful-paint'),None)
                            record['load_resources']=b.js("return performance.getEntriesByType('resource').map(r=>({name:r.name,type:r.initiatorType,ms:r.duration,bytes:r.transferSize}))")
                            record['load_requests']=len(requests)-start
                            if page=='experiment':
                                b.js("document.querySelector('[data-depth=\"2\"]').click()")
                            if page=='registry':
                                b.wait("return document.getElementById('registry-frame').contentWindow.eval('D!==null')")
                                b.js("const d=document.getElementById('registry-frame').contentDocument,n=d.getElementById('res-kind');d.getElementById('res-host').value='all';n.value='all';n.dispatchEvent(new Event('input'))")
                            before=len(requests)
                            try:
                                record['switch_ms']=round(settle(b,SWITCH[page]),2)
                            except Exception as error:record['switch_unavailable']=str(error)
                            record['switch_requests']=len(requests)-before
                            if page=='results':
                                # Read existing media only; record actual decoded-frame readiness.
                                before=sum('/video?' in r['path'] or '/api/launch/artifact' in r['path'] for r in handler.starts) if args.live else 0
                                b.js("window.frameMs=null;window.frameError=null;const r=runs.find(r=>r._videos?.length);if(!r){frameError='No recorded video';}else{const v=document.getElementById('video-player');v.pause();v.removeAttribute('src');v.load();videoRun=null;videoFile=null;window.frameStarted=performance.now();v.addEventListener('loadeddata',()=>{frameMs=performance.now()-frameStarted},{once:true});v.addEventListener('error',()=>{frameError=v.error?.message||'media error'},{once:true});workbenchResults.select(r._folder);const option=mediaOptions(r).find(o=>o.episode&&r._videos.includes(o.episode.video_file));if(option)chooseEpisode(option.episode.episode_index,false);else selectDetailTab('media');if(v.readyState>=2)frameMs=performance.now()-frameStarted;}")
                                try:b.wait('return frameMs!==null||frameError!==null')
                                except AssertionError:b.js("window.frameError='No decoded frame within 10s'")
                                record['video_first_frame_ms']=b.js('return window.frameMs')
                                record['video_error']=b.js('return window.frameError')
                                record['video_url']=b.js("return document.getElementById('video-player').currentSrc")
                                record['video_requests']=(sum('/video?' in r['path'] or '/api/launch/artifact' in r['path'] for r in handler.starts)-before) if args.live else 0
                                if record['video_first_frame_ms'] is not None:
                                    record['playback_refresh_ms']=round(settle(b,"const v=document.getElementById('video-player'),url=v.currentSrc;await v.play();await refresh();if(v.currentSrc!==url||v.paused)throw Error('Polling interrupted playback');v.pause();"),2)
                                    record['playback_preserved']=True
                            # Polling must preserve a draft; no submit action is performed.
                            if page=='launch':
                                record['draft_preserved']=b.js("const n=document.getElementById('launch-tag');n.value='acceptance-unsaved-draft';n.dispatchEvent(new Event('input',{bubbles:true}));window.draftCheck=false;Promise.all([refreshLaunchJobs(),refreshAllInference()]).then(()=>draftCheck=n.value==='acceptance-unsaved-draft');return true")
                                b.wait('return window.draftCheck')
                        except Exception as error:record['error']=str(error)
                        samples.append(record)
                        (out/'trace.json').write_text(json.dumps(dict(samples=samples,requests=handler.reads,writes=handler.writes),ensure_ascii=False,indent=2))
                        print(json.dumps({k:v for k,v in record.items() if k not in ('load_resources','navigation')},ensure_ascii=False),flush=True)
    finally:
        http.shutdown()
        medians=[]
        for page in args.pages:
            for cache in ('cold','hot'):
                values=[r for r in samples if r['page']==page and r['cache']==cache]
                row=dict(page=page,cache=cache,samples=len(values))
                for metric in ('fcp_ms','load_ms','load_requests','switch_ms','switch_requests','video_first_frame_ms','video_requests'):
                    valid=[r[metric] for r in values if isinstance(r.get(metric),(int,float))]
                    row[metric]=round(statistics.median(valid),2) if valid else None
                    row[metric+'_n']=len(valid)
                medians.append(row)
        (out/'medians.json').write_text(json.dumps(medians,ensure_ascii=False,indent=2))
        assert not handler.writes,handler.writes


if __name__=='__main__':main()
