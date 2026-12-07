"""Explicitly invoked read-only real-8765 result/video acceptance; no GPU jobs."""
import json
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen
from inference_evaluation_browser import Browser


def main():
    with tempfile.TemporaryDirectory(prefix='v094-live-browser-') as profile:
        process = subprocess.Popen(['/usr/bin/firefox','--headless','--no-remote','--marionette',
                                    '--profile',profile], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    b=Browser()
                    break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError('Firefox unavailable')
            b.command('WebDriver:NewSession',{'capabilities':{}})
            b.command('WebDriver:Navigate',{'url':'http://127.0.0.1:8765/?benchmark=b1k2026&page=results'})
            b.wait("return !!window.workbenchResults?.current()")
            b.js("window.benchmarkWorkbench.selectRun({run:'9041e60adb9f'}).catch(e=>document.body.dataset.liveError=e.message)")
            b.wait("return window.workbenchResults.current()?._logical_batch?.id==='v01-train001-12k-tenstate-v092'")
            evidence=b.js("const r=window.workbenchResults.current();return {batch:r._logical_batch,episodes:r._episodes.length,videos:r._videos.length,success:r.successful_episodes,valid:r.completed_episodes,capabilities:r._capabilities}")
            assert evidence['episodes']==evidence['videos']==evidence['valid']==10
            assert evidence['success']==0
            playback=[]
            for index in range(1,11):
                b.js(f'chooseEpisode({index},false)')
                b.wait("return $('video-player').readyState>=2 && !$('video-player').error")
                result=b.js("const v=$('video-player'),r=window.workbenchResults.current(),e=mediaEpisodes(r).find(e=>e.episode_index==="+str(index)+");return {source:e.source_episode_id,seed:e.seed,url:v.currentSrc,width:v.videoWidth,height:v.videoHeight,target:episodeTarget(r,e),error:v.error?.code||null}")
                with urlopen(Request(result['url'],headers={'Range':'bytes=0-1023'}),timeout=10) as response:
                    result['http_range']=response.status
                    result['range_bytes']=len(response.read())
                    assert response.status==206 and result['range_bytes']==1024
                assert result['width']>0 and result['height']>0 and result['error'] is None
                playback.append(result)
            print(json.dumps(dict(evidence=evidence,playback=playback),ensure_ascii=False))
            b.command('Marionette:Quit',{'flags':['eForceQuit']})
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)


if __name__=='__main__':
    main()
